"""Run an independent episodic TD3 adaptation in each S2 juggling simulator.

From the repository root, point --root at a directory containing the CRL
dr_sets.json and pass --crl for the pretrained final_policy.msgpack.
Run --mode source --arm task and --mode source --arm fit before starting
their dependent trials. Use --mode target --target s2_0 --arm A --seed 0
for a single target trial. See ARMS below for the complete comparison.
"""

import argparse
import copy
import json
import os
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from scripts.td3.td3_online_real_finetune import _critic_update, _actor_update
from scripts.td3.deterministic_agent import DeterministicAgent
from scripts.td3.helper.q_network import TD3QNetwork
from .crl_env import load_sim_config, make_env, policy_state
from .train_jg0 import lattice_goals

GOALS = lattice_goals()
CENTER = 17
S2 = json.loads(Path("configs/crl/sim2sim/targets.json").read_text())
START = time.monotonic()


def log(*args):
    print(round(time.monotonic() - START, 2), *args, flush=True)


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


class DirectCRL(nn.Module):
    """Single deterministic member of jg0; all layers receive task gradients."""

    def __init__(self):
        super().__init__()
        self.register_buffer("goal", torch.tensor(GOALS[CENTER]))
        self.layers = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(512 if k else 36, 512), nn.LayerNorm(512, eps=1e-6), nn.SiLU())
                for k in range(9)
            ]
        )
        self.mean = nn.Linear(512, 2)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                nn.init.zeros_(m.bias)

    def get_action(self, x, goal=None):
        if goal is None:
            goal = self.goal.expand(len(x), -1)
        x = self.layers[0](torch.cat((x, goal), -1))
        for offset in (1, 5):
            res = x
            for k in range(offset, offset + 4):
                x = self.layers[k](x)
            x = x + res
        return self.mean(x).tanh()


def crl_actor(file, head=0):
    import msgpack

    state = msgpack.unpackb(file.read_bytes())
    cfg = state["config"]
    assert not cfg["ctx_actor"] and cfg["layer_norm"] and not cfg["use_relu"]
    p = state["state"]["heads"]["params"]["modules_actor"]
    trunk = p["ResidualMLP_0"]

    def arr(v):
        shape, dtype, data = msgpack.unpackb(v.data)
        return torch.tensor(np.frombuffer(data, dtype).reshape(shape)[head].copy())

    net = DirectCRL()
    with torch.no_grad():
        for k, (linear, norm, _) in enumerate(net.layers):
            d = trunk[f"Dense_{k}"]
            ln = trunk[f"LayerNorm_{k}"]
            linear.weight.copy_(arr(d["kernel"]).T)
            linear.bias.copy_(arr(d["bias"]))
            norm.weight.copy_(arr(ln["scale"]))
            norm.bias.copy_(arr(ln["bias"]))
        net.mean.weight.copy_(arr(p["Dense_0"]["kernel"]).T)
        net.mean.bias.copy_(arr(p["Dense_0"]["bias"]))
    return net


def task_actor():
    return DeterministicAgent(
        SimpleNamespace(
            single_observation_space=SimpleNamespace(shape=(32,)),
            single_action_space=SimpleNamespace(shape=(2,)),
        )
    )


def load_actor(checkpoint):
    """Load a trained.pt or transfer.pt for CPU inference on policy_state rows."""
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    actor = {"DirectCRL": DirectCRL, "DeterministicAgent": task_actor}[weights["actor_type"]]()
    actor.load_state_dict(weights["actor"])
    return actor.eval()


class Replay:
    # Rows are [s(32), a(2), reward, terminated, next_s(32), goal index, episode end].
    def __init__(self, capacity):
        self.data = torch.zeros(capacity, 70, device="cuda")
        self.n = torch.ones((), device="cuda", dtype=torch.long)
        self.count = 0

    def add(self, rows):
        x = torch.as_tensor(rows, dtype=torch.float32, device="cuda")
        start = self.count % len(self.data)
        m = min(len(x), len(self.data) - start)
        self.data[start : start + m].copy_(x[:m])
        self.data[: len(x) - m].copy_(x[m:])
        self.count += len(x)
        self.n.fill_(min(self.count, len(self.data)))

    def sample(self, size):
        idx = (torch.rand(size, device="cuda") * self.n).long().clamp_max(self.n - 1)
        v = self.data.index_select(0, idx)
        return dict(
            observations=v[:, :30],
            prev_actions=v[:, 30:32],
            actions=v[:, 32:34],
            rewards=v[:, 34],
            dones=v[:, 35],
            next_observations=v[:, 36:66],
        )


class Learner:
    def __init__(self, actor, source=False, init=None, only_actor=False):
        self.cfg = SimpleNamespace(
            batch_size=512,
            gamma=0.975,
            tau=0.005,
            target_network_frequency=1,
            policy_noise=0.2,
            noise_clip=0.5,
            h_transform_eps=0.001,
            use_last_action_in_policy_state=True,
        )
        self.replay = Replay(100000 if source else 34000)
        self.actor = actor.cuda()
        self.q = nn.ModuleList([TD3QNetwork(30, 2, 64, 2) for _ in range(2)]).cuda()
        self.ta, self.tq = copy.deepcopy(self.actor), copy.deepcopy(self.q)
        self.ao = torch.optim.Adam(
            self.actor.parameters(), lr=3e-4 if source else 1e-5, fused=True, capturable=True
        )
        self.qo = torch.optim.Adam(self.q.parameters(), lr=0.001, fused=True, capturable=True)
        self.models = dict(actor=self.actor, critic=self.q, actor_target=self.ta, critic_target=self.tq)
        self.state = SimpleNamespace(
            actor=self.actor,
            actor_target=self.ta,
            qfs=self.q,
            qfs_target=self.tq,
            actor_optimizer=self.ao,
            q_optimizer=self.qo,
            qf1=self.q[0],
            total_actor_updates=0,
            total_updates=0,
            action_low=-1.0,
            action_high=1.0,
            target_critic_subset_size=None,
        )
        self.uq = self.ua = 0
        self.capture()
        if init:
            ckpt = torch.load(init, map_location="cpu", weights_only=True)
            if only_actor:
                for net in [self.actor, self.ta]:
                    net.load_state_dict(ckpt["actor"])
            else:
                self.restore(ckpt)
        self.cpu = copy.deepcopy(self.actor).cpu().eval()

    def capture(self):
        # The actual real-world updates run in separate graphs. Restore parameters and
        # Adam counters in place, since captured kernels retain their original pointers.
        initial = {k: copy.deepcopy(m.state_dict()) for k, m in self.models.items()}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())

        def critic():
            return _critic_update(self.cfg, self.cfg, self.replay, self.state)[0]

        def actor():
            return _actor_update(self.cfg, self.cfg, self.replay, self.state)[0]

        with torch.cuda.stream(stream):
            for _ in range(4):
                critic()
                actor()
            self.cg, self.ag = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.cg, stream=stream):
                self.closs = critic()
            with torch.cuda.graph(self.ag, stream=stream):
                self.aloss = actor()
        torch.cuda.synchronize()
        for k, m in self.models.items():
            m.load_state_dict(initial[k])
        for opt in [self.ao, self.qo]:
            for st in opt.state.values():
                for v in st.values():
                    v.zero_()

    def restore(self, ckpt):
        for k, m in self.models.items():
            m.load_state_dict(ckpt[k])
        for key, opt in [("ao", self.ao), ("qo", self.qo)]:
            for dest, src in zip(opt.state.values(), ckpt[key], strict=True):
                for k, v in dest.items():
                    v.copy_(src[k])

    def weights(self):
        return dict(
            **{k: m.state_dict() for k, m in self.models.items()},
            ao=list(self.ao.state.values()),
            qo=list(self.qo.state.values()),
            actor_type=type(self.actor).__name__,
            uq=self.uq,
            ua=self.ua,
        )

    def train(self, k, delay):
        assert self.replay.count
        for j in range(1, k + 1):
            self.cg.replay()
            if delay and j % delay == 0:
                self.ag.replay()
        self.uq += k
        self.ua += k // delay if delay else 0

    def sync(self):
        self.cpu.load_state_dict(self.actor.state_dict())
        return self.cpu

    def losses(self):
        vals = [float(self.closs), float(self.aloss) if self.ua else 0.0]
        assert np.isfinite(vals).all(), vals
        return vals


def cfg_env(params, source=False):
    sim = S2["sims"]["clean" if source else "noisy"]
    cfg = load_sim_config(max_timesteps=250)
    cfg["simulator_params"].update(sim["sim_overrides"])
    cfg["simulator_params"].update(params)
    return make_env(cfg, 42, sim["action_latency"])


def reset(env, seed):
    return policy_state(env.reset(seed=int(seed))[0], np.zeros(2))


@torch.no_grad()
def action(net, x, g=CENTER):
    inp = torch.as_tensor(x, dtype=torch.float32)
    if g != CENTER:
        return net.get_action(inp, torch.tensor(GOALS[g]).expand(len(inp), -1)).numpy()
    return net.get_action(inp).numpy()


def smoke(args):
    torch.manual_seed(37)
    for actor in [task_actor(), crl_actor(args.crl)]:
        l = Learner(actor)
        env = cfg_env(S2["settings"]["s2"]["targets"]["s2_0"])
        x = reset(env, 123)
        rows = []
        for j in range(180):
            a = action(l.cpu, x[None])[0]
            o, r, d, tr, _ = env.step(a)
            y = policy_state(o, a)
            rows.append(np.r_[x, a, r, d, y, 17, d or tr])
            x = reset(env, 124 + j) if d or tr else y
        l.replay.add(np.array(rows))
        start = time.monotonic()
        l.train(100, 0)
        assert all(torch.equal(a.cpu(), b) for a, b in zip(l.actor.parameters(), l.cpu.parameters()))
        l.train(1000, 20)
        loss = l.losses()
        dt = time.monotonic() - start
        assert all(int(s["step"]) == 1100 for s in l.qo.state.values())
        assert all(int(s["step"]) == 50 for s in l.ao.state.values())
        assert not torch.equal(next(l.actor.parameters()).cpu(), next(l.cpu.parameters()))
        log(
            type(actor).__name__,
            len(rows),
            loss,
            "ms per Q update",
            dt / 1.1,
            "memory",
            torch.cuda.max_memory_allocated() / 1e6,
        )
        del l
    log("passed")


class CleanDraws:
    """Replay CRL's ID sampling distribution and exclusion balls from its saved split."""

    def __init__(self, path, seed):
        spec = json.loads(path.read_text())
        self.keys = spec["params"]
        lo, hi = np.array(spec["lo"]), np.array(spec["hi"])
        sets = spec["sets"]
        self.lo, self.span = lo, hi - lo
        self.val = sets["val_id"]
        holdout = np.concatenate([sets[k] for k in ("test_id", "val_id", "s1_id", "s2")])
        self.hold = (holdout - lo) * 2 / self.span - 1
        self.r = spec["r_excl"]
        self.rng = np.random.default_rng(seed)

    def sample(self):
        while True:
            u = self.rng.uniform(-1, 1, len(self.keys))
            if np.linalg.norm(self.hold - u, axis=1).min() > self.r:
                return dict(zip(self.keys, (self.lo + (u + 1) * self.span / 2).tolist()))


def source_worker(conn, split, seed):
    rng = np.random.default_rng(seed)
    draws = CleanDraws(split, seed + 300)
    n = 5
    while True:
        cmd = conn.recv()
        if isinstance(cmd, str):
            if cmd == "stop":
                return
            envs = [cfg_env(draws.sample(), source=True) for _ in range(n)]
            lengths = np.zeros(n, int)
            x = np.stack([reset(e, rng.integers(2**30)) for e in envs])
            conn.send(x)
            continue
        rows = np.empty((n, 70), np.float32)
        for k, env in enumerate(envs):
            a = cmd[k]
            o, r, d, tr, _ = env.step(a.copy())
            y = policy_state(o, a)
            lengths[k] += 1
            end = d or tr or lengths[k] >= 250
            rows[k, :32] = x[k]
            rows[k, 32:34] = a
            rows[k, 34:36] = r, d
            rows[k, 36:68] = y
            rows[k, 68:] = CENTER, end
            if end:
                lengths[k] = 0
                y = reset(env, rng.integers(2**30))
            x[k] = y
        conn.send((x, rows))


def source_eval(actor, split):
    draws = CleanDraws(split, 0)
    envs = [cfg_env(dict(zip(draws.keys, p)), True) for p in draws.val]
    rewards = np.zeros(len(envs))
    lengths = np.zeros(len(envs), int)
    x = np.stack([reset(e, 500000 + i) for i, e in enumerate(envs)])
    alive = np.ones(len(envs), bool)
    for _ in range(250):
        if not alive.any():
            break
        actions = action(actor, x)
        for i in np.flatnonzero(alive):
            o, r, d, tr, _ = envs[i].step(actions[i].copy())
            x[i] = policy_state(o, actions[i])
            rewards[i] += r
            lengths[i] += 1
            alive[i] = not (d or tr)
    return rewards.tolist(), lengths.tolist()


def source(args):
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    split = args.root / "dr_sets.json"
    fit = args.arm == "fit"
    assert fit or args.arm == "task"
    out = args.root / "source" / args.arm
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    torch.manual_seed(0)
    net = crl_actor(args.crl) if fit else task_actor()
    n = 40
    conns, workers = [], []
    for i in range(8):
        c, w = ctx.Pipe()
        proc = ctx.Process(target=source_worker, args=(w, split, 3200 + i), daemon=True)
        proc.start()
        conns.append(c)
        workers.append(proc)
    learner = Learner(net, source=True)
    best = -np.inf
    limit = 200000 if fit else 1000000
    history = []
    for t in range(0, limit, n):
        if t % 40000 == 0:
            for c in conns:
                c.send("draw")
            x = np.concatenate([c.recv() for c in conns])
        if t < 20000 and not fit:
            a = rng.uniform(-1, 1, (n, 2)).astype(np.float32)
        else:
            a = np.clip(action(learner.cpu, x) + rng.normal(0, 0.1, (n, 2)), -1, 1).astype(np.float32)
        for c, batch in zip(conns, np.split(a, 8)):
            c.send(batch)
        replies = [c.recv() for c in conns]
        x = np.concatenate([z[0] for z in replies])
        rows = np.concatenate([z[1] for z in replies])
        learner.replay.add(rows)
        if t >= (5000 if fit else 20000):
            learner.train(20 if fit else 12, 0 if fit else 4)
        if (t + n) % 1000 == 0 and not fit:
            learner.sync()
        if (t + n) % 20000 == 0:
            log("source", args.arm, t + n, learner.uq, learner.ua, learner.losses() if learner.uq else None)
        if (t + n) % 100000 == 0 or t + n == limit:
            actor = learner.sync()
            val, lengths = source_eval(actor, split)
            history.append(dict(t=t + n, val=val, lengths=lengths, losses=learner.losses()))
            log("validation", t + n, np.mean(val), np.mean(lengths))
            bundle = dict(learner.weights(), env_steps=t + n, history=history)
            save(bundle, out / f"step_{t+n}.pt")
            if fit or np.mean(val) > best:
                save(bundle, out / "transfer.pt")
                best = np.mean(val)
            (out / "metrics.json").write_text(json.dumps(history))
    for c in conns:
        c.send("stop")
    for p in workers:
        p.join()
    log("source finished", args.arm, best)


# Arm: (initial behavior, downstream actor, transferred critic)
ARMS = {
    "A": ("center", "crl", None),
    "B": ("weighted", "crl", None),
    "C": ("uniform", "crl", None),
    "D": ("weighted", "random", None),
    "E": ("random", "random", None),
    "F": ("center", "crl", "fit"),
    "G": ("task", "task", None),
    "H": ("task", "task", "task"),
}


def sample_goal(method, counts, sums, rng):
    if method == "random":
        return -1
    if method in ("center", "task"):
        return CENTER
    if method == "uniform":
        return int(rng.integers(35))
    assert method == "weighted"
    unseen = np.flatnonzero(counts == 0)
    if len(unseen):
        return int(rng.choice(unseen))
    means = sums / counts
    w = np.exp((means - means.max()) / max(means.std(), 1))
    return int(rng.choice(35, p=0.9 * w / w.sum() + 0.1 / 35))


def episode(env, actor, sd, cap, goal, rng=None):
    x = reset(env, sd)
    rows = np.empty((cap, 70), np.float32)
    hits = 0
    for t in range(cap):
        if goal == -1:
            a = rng.uniform(-1, 1, size=2).astype(np.float32)
        else:
            a = action(actor, x[None], goal)[0]
            if rng is not None:
                a = np.clip(a + rng.normal(0, 0.1, 2), -1, 1).astype(np.float32)
        o, r, d, tr, info = env.step(a.copy())
        y = policy_state(o, a)
        hits += info["paddle_puck_collision_count"]
        rows[t, :32] = x
        rows[t, 32:34] = a
        rows[t, 34:36] = r, d
        rows[t, 36:68] = y
        rows[t, 68:] = goal, d or tr or t + 1 == cap
        x = y
        if d or tr:
            break
    rows = rows[: t + 1]
    assert np.isfinite(rows).all()
    return rows, hits


def evaluate(params, actor, seed):
    env = cfg_env(params)
    scores = []
    for i in range(10):
        sd = 8000000 + 10 * seed + i
        rows, hits = episode(env, actor, sd, 250, CENTER)
        scores.append(dict(seed=sd, steps=len(rows), score=float(rows[:, 34].sum()), contact_steps=hits))
    return scores


def target(args):
    arm = args.arm
    sd = args.seed
    collector, architecture, prefit = ARMS[arm]
    job = f"{args.target}_{arm}_{sd}"
    out = args.root / "targets" / job
    out.mkdir(exist_ok=True, parents=True)
    if (out / "result.json").exists():
        log("already done", job)
        return
    params = S2["settings"]["s2"]["targets"][args.target]
    init = (
        args.root / "source" / (prefit or "task") / "transfer.pt"
        if prefit or architecture == "task"
        else None
    )
    if init and not init.exists():
        raise FileNotFoundError(init)
    torch.manual_seed(200 + sd)
    if architecture == "random":
        actor = DirectCRL()
    elif architecture == "task":
        actor = task_actor()
    else:
        actor = crl_actor(args.crl)
    torch.manual_seed(400 + sd)
    l = Learner(actor, init=init, only_actor=arm == "G")
    # Full transfer inherits Adam's source step numbers. Keep target update counts local.
    prior_a = int(next(iter(l.ao.state.values()))["step"])
    prior_q = int(next(iter(l.qo.state.values()))["step"])
    assert (prior_a > 0) == (arm == "H")
    assert (prior_q > 0) == (prefit is not None)
    if architecture == "crl":
        ref = crl_actor(args.crl)
        assert all(torch.equal(x, y) for x, y in zip(ref.parameters(), l.cpu.parameters()))
    initial = copy.deepcopy(l.cpu)
    before = evaluate(params, initial, sd)
    log("before", job, np.mean([e["score"] for e in before]))
    if arm == "D":
        behavior = crl_actor(args.crl)
    else:
        behavior = initial
    env = cfg_env(params)
    counts, sums = np.zeros(35), np.zeros(35)
    goals = np.random.default_rng(5000 + sd)
    # Paired random streams independent of goal selection and episode lengths.
    records = []
    torch.cuda.manual_seed(600 + sd)
    offset = 0
    for phase, limit in [("warm", 5000), ("online", 34000)]:
        steps = 0
        next_log = 5000
        eps = 0
        online = phase == "online"
        stream = 10000000 + sd * 100000 + (50000 if online else 0)
        while offset < limit:
            goal = CENTER if online else sample_goal(collector, counts, sums, goals)
            rows, hits = episode(
                env,
                l.cpu if online else behavior,
                stream + eps,
                min(250, limit - offset),
                goal,
                np.random.default_rng(stream + eps + 2000000),
            )
            score = float(rows[:, 34].sum())
            length = len(rows)
            if not online and goal >= 0:
                counts[goal] += 1
                sums[goal] += score
            l.replay.add(rows)
            offset += length
            steps += length
            eps += 1
            if online:
                l.train(5 * length, 20)
                l.sync()
            record = dict(
                phase=phase,
                goal=goal,
                seed=stream + eps - 1,
                t=offset,
                steps=length,
                score=score,
                contact_steps=hits,
                uq=l.uq,
                ua=l.ua,
            )
            if online:
                record["losses"] = l.losses()
            records.append(record)
            if steps >= next_log or offset == limit:
                log("progress", job, phase, offset, l.uq, l.ua, record.get("losses"))
                if online and steps >= next_log:
                    save(l.cpu.state_dict(), out / f"actor_at_{offset}.pt")
                next_log += 5000
        if not online:
            l.train(25000, 0)
            log("critic warmup", job, l.losses())
            assert all(torch.equal(x.cpu(), y) for x, y in zip(l.actor.parameters(), initial.parameters()))
            save(l.q.state_dict(), out / "warm_critics.pt")
    assert l.uq == 170000 and l.replay.count == 34000
    assert all(int(s["step"]) == prior_a + l.ua for s in l.ao.state.values())
    assert all(int(s["step"]) == prior_q + l.uq for s in l.qo.state.values())
    assert all(torch.isfinite(p).all() for net in l.models.values() for p in net.parameters())
    changes = {
        k: float((v.detach() - dict(initial.named_parameters())[k].detach()).norm())
        for k, v in l.cpu.named_parameters()
    }
    assert next(iter(changes.values())) > 0
    save(dict(l.weights(), arm=arm, seed=sd, target=args.target), out / "trained.pt")
    reloaded = torch.load(out / "trained.pt", map_location="cpu", weights_only=True)
    l.cpu.load_state_dict(reloaded["actor"])
    after = evaluate(params, l.cpu, sd)
    total = offset + sum(x["steps"] for x in before + after)
    assert total <= 39000
    np.save(out / "replay.npy", l.replay.data.cpu().numpy())
    result = dict(
        arm=arm,
        seed=sd,
        target=args.target,
        params=params,
        collector=collector,
        actor=architecture,
        prefit=prefit,
        transitions=total,
        uq=l.uq,
        ua=l.ua,
        changes=changes,
        before=before,
        after=after,
        episodes=records,
        host=socket.gethostname(),
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    temp = out / "result.tmp"
    temp.write_text(json.dumps(result, allow_nan=False))
    temp.rename(out / "result.json")
    log("done", job, total, np.mean([e["score"] for e in after]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--crl", type=Path, default=Path("/var/local/mrudolph/s2goal27/final_policy.msgpack"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arm")
    p.add_argument("--target")
    args = p.parse_args()
    log(socket.gethostname(), torch.cuda.get_device_name(), args)
    torch.set_num_threads(1)
    if args.mode == "smoke":
        smoke(args)
    elif args.mode == "source":
        source(args)
    elif args.mode == "target":
        target(args)
    else:
        raise ValueError(args.mode)


if __name__ == "__main__":
    main()
