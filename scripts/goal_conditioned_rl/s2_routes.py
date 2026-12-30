"""Adapt a reward-blind CRL actor in one noisy target. See s2_routes_eval for testing.

Extract a clean member once from the original final_policy.msgpack with --extract.
Training uses the archived online TD3 updates. No source reward Q or optimizer is loaded.
"""

import argparse
import copy
import hashlib
import json
import os
import random
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from scripts.rma.history import pad_episode
from scripts.td3.helper.q_network import TD3QNetwork

from .crl_env import StateBuilder
from .s2_online import DirectCRL, Learner, cfg_env, crl_actor, load_actor, log, save
from .s2_routes_eval import TARGETS as NOISY_TARGETS
from .train_jg0 import PUCK_R, TABLE_X_TOP, TABLE_Y

TARGETS = {**NOISY_TARGETS, "proxy": {}}
STATE = 432  # 30 observed features, previous command, 50 x 8 history
WIDTH = 2 * STATE + 6  # x, action, reward, terminated, next x, reset flag, contact frames
METHODS = ("goal", "residual", "hybrid", "scratch", "collector", "full")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


class Routes(nn.Module):
    """The goal lies in the original continuous command box. Velocities stay zero."""

    def __init__(self, base, method, scale=0.15, goal_scale=1.0, history=True):
        super().__init__()
        self.method, self.scale, self.history = method, scale, history
        self.config = {"method": method, "scale": scale, "goal_scale": goal_scale, "history": history}
        self.base = base.eval().requires_grad_(False) if base is not None else None
        self.has_goal = method in ("goal", "hybrid")
        self.has_residual = method in ("residual", "hybrid")
        if not (0 <= goal_scale <= 1 and 0 <= scale <= 2):
            raise ValueError(self.config)
        radius = torch.tensor([-TABLE_X_TOP / 2 - PUCK_R, TABLE_Y - PUCK_R])
        self.register_buffer("radius", goal_scale * radius)
        if history:
            self.encoder = nn.Sequential(
                nn.Linear(400, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 16), nn.Tanh()
            )
        self.trunk = nn.Sequential(
            nn.Linear(48 if history else 32, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        self.output = nn.Linear(64, 4 if method == "hybrid" else 2)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def components(self, x):
        short = x[:, :32]
        inp = torch.cat((short, self.encoder(x[:, 32:])), 1) if self.history else short
        v = self.output(self.trunk(inp)).tanh()
        if self.base is None:
            return v, None, None
        g = self.base.goal.expand(len(x), -1)
        if self.has_goal:
            g = torch.cat((g[:, :2] + self.radius * v[:, :2], g[:, 2:]), dim=1)
        # Frozen parameters must still pass d(action)/d(goal).
        a = self.base.get_action(short, g)
        correction = self.scale * v[:, -2:] if self.has_residual else torch.zeros_like(a)
        return (a + correction).clamp(-1, 1), g, correction

    def get_action(self, x):
        return self.components(x)[0]


class ShortPolicy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor

    def get_action(self, x):
        return self.actor.get_action(x[:, :32])


def load_policy(checkpoint):
    """Load a self-contained actor on CPU. All adapters use the same 432-value input."""
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "lead" in ckpt:
        from .s2_lead import load_lead

        return load_lead(ckpt)
    if "project" in ckpt:
        from .s2_project import load_projected

        return load_projected(ckpt)
    if "affine" in ckpt:
        from .s2_route_search import load_affine

        return load_affine(ckpt)
    if "strike" in ckpt:
        from .s2_strike import load_strike

        return load_strike(ckpt)
    if "route" not in ckpt:
        return ShortPolicy(load_actor(checkpoint)).eval()
    cfg = ckpt["route"]
    if cfg["method"] == "full":
        net = ShortPolicy(DirectCRL())
    else:
        base = None if cfg["method"] in ("collector", "scratch") else DirectCRL()
        net = Routes(base, **cfg)
    net.load_state_dict(ckpt["actor"], strict=True)
    return net.eval()


class Buffer:
    """The full observation and pre-command history are aligned online before insertion."""

    def __init__(self, capacity):
        self.data = torch.zeros(capacity, WIDTH, device="cuda")
        self.n = torch.ones((), dtype=torch.long, device="cuda")
        self.count = 0

    def add(self, rows):
        end = self.count + len(rows)
        assert end <= len(self.data)
        self.data[self.count : end].copy_(torch.from_numpy(rows))
        self.count = end
        self.n.fill_(end)

    def sample(self, size):
        ix = (torch.rand(size, device="cuda") * self.n).long().clamp_max(self.n - 1)
        v = self.data.index_select(0, ix)
        return {
            "observations": v[:, :STATE],
            "prev_actions": v[:, 30:32],
            "actions": v[:, STATE : STATE + 2],
            "rewards": v[:, STATE + 2],
            "dones": v[:, STATE + 3],
            "next_observations": v[:, STATE + 4 : STATE * 2 + 4],
        }


class CommandQ(TD3QNetwork):
    """Include both pending commands. The latest action is also the most recent history entry."""

    def __init__(self):
        super().__init__(34, 2, 64, 2)

    def forward(self, x, a):
        return super().forward(torch.cat((x[:, :32], x[:, -10:-8]), 1), a)


class RouteLearner(Learner):
    """Reuse the real learner's actor and critic steps, coupled targets and graph capture."""

    def __init__(self, actor, args):
        self.cfg = SimpleNamespace(
            batch_size=args.batch,
            gamma=args.gamma,
            tau=0.005,
            target_network_frequency=1,
            policy_noise=args.smoothing,
            noise_clip=0.5,
            h_transform_eps=0.001,
            use_last_action_in_policy_state=False,  # already in x
        )
        self.replay = Buffer(args.steps)
        self.actor = actor.cuda()
        self.q = nn.ModuleList([CommandQ(), CommandQ()]).cuda()
        self.ta, self.tq = copy.deepcopy(self.actor), copy.deepcopy(self.q)
        self.ao = torch.optim.Adam(
            [p for p in self.actor.parameters() if p.requires_grad], lr=args.lr, fused=True, capturable=True
        )
        self.qo = torch.optim.Adam(self.q.parameters(), lr=args.q_lr, fused=True, capturable=True)
        self.models = {
            "actor": self.actor,
            "critic": self.q,
            "actor_target": self.ta,
            "critic_target": self.tq,
        }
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
        self.cpu = copy.deepcopy(self.actor).cpu().eval()


def rollout(env, actor, seed, cap, noise):
    """Only policy observations and previously issued commands enter either network."""
    history = StateBuilder(50)
    obs = env.reset(seed=seed)[0]
    prev = np.zeros(2, np.float32)
    history.reset(env, obs)
    x = history.state(env, obs, prev)
    rng = np.random.default_rng(seed + 2_000_000)
    rows = np.empty((cap, WIDTH), np.float32)
    with torch.inference_mode():
        for i in range(cap):
            if actor is None:
                a = rng.uniform(-1, 1, 2).astype(np.float32)
            else:
                a = actor.get_action(torch.from_numpy(x[None]))[0].numpy()
                a = np.clip(a + rng.normal(0.0, noise, 2), -1, 1).astype(np.float32)
            history.push(obs, a)
            obs, r, done, trunc, info = env.step(a.copy())
            y = history.state(env, obs, a)
            rows[i, :STATE] = x
            rows[i, STATE : STATE + 2] = a
            rows[i, STATE + 2 : STATE + 4] = r, done
            rows[i, STATE + 4 : -2] = y
            rows[i, -2:] = done or trunc or i + 1 == cap, bool(info["paddle_puck_collision_count"])
            x = y
            if done or trunc:
                break
    rows = rows[: i + 1]
    assert np.isfinite(rows).all()
    return rows


def expand_replay(compact):
    """Reconstruct every pre- and post-command window from a completed run."""
    assert compact.shape[1] == 70 and compact[-1, -2] == 1
    rows = np.empty((len(compact), WIDTH), np.float32)
    rows[:, :32] = compact[:, :32]
    rows[:, STATE : STATE + 36] = compact[:, 32:68]
    rows[:, -2:] = compact[:, -2:]
    start = 0
    for end in np.flatnonzero(compact[:, -2]) + 1:
        part = compact[start:end]
        assert not part[0, 30:32].any()
        assert np.array_equal(part[:, 32:34], part[:, 66:68])
        assert np.array_equal(part[1:, :32], part[:-1, 36:68])
        padded = pad_episode(np.c_[part[:, 12:15], part[:, 27:30]], part[:, 32:34], 50)
        hist = np.lib.stride_tricks.sliding_window_view(padded, (50, 8)).reshape(len(part) + 1, 400)
        rows[start:end, 32:STATE] = hist[:-1]
        rows[start:end, STATE + 36 : -2] = hist[1:]
        start = end
    return rows


def train(args):
    root = args.root
    job = f"{args.target}_{args.method}_{args.seed}"
    out = root / "runs" / args.group / job
    out.mkdir(parents=True, exist_ok=True)
    meta = {k: v for k, v in vars(args).items() if k not in ("root", "extract") and v is not None}
    meta["base_sha256"] = digest(root / "base.pt")
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != meta:
        raise ValueError("Choose another group for a changed configuration")
    if (out / "result.json").exists():
        log("complete", job)
        return
    write_json(out / "config.json", meta)
    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(200 + seed)
    base = load_actor(root / "base.pt")
    assert isinstance(base, DirectCRL)
    frozen = ShortPolicy(copy.deepcopy(base))
    if args.method == "full":
        actor = ShortPolicy(base)
        route = {"method": "full"}
    else:
        actor = Routes(
            None if args.method in ("scratch", "collector") else base,
            args.method,
            args.scale,
            args.goal_scale,
            not args.no_history,
        )
        route = actor.config
    torch.manual_seed(400 + seed)
    learner = RouteLearner(actor, args)
    env = cfg_env(TARGETS[args.target])
    torch.cuda.manual_seed(600 + seed)
    logs, n = [], 0
    start = time.monotonic()
    probe = None
    warm_hash = None
    checkpoints = []
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        learner.restore(state)
        learner.uq, learner.ua = state["uq"], state["ua"]
        learner.sync()
        learner.replay.add(state["replay"].numpy())
        n = learner.replay.count
        logs, checkpoints = state["episodes"], state["checkpoints"]
        warm_hash = state["warm_hash"]
        probe = state["replay"][: args.warm : 5, :STATE].contiguous()
        torch.cuda.set_rng_state(state["cuda_rng"])
        log("resuming at episode boundary", n)
        del state
    elif args.extend:
        # Continue at a fresh reset. Only the replay and training state enter
        # this continuation. Evaluation files never enter the learning path.
        prior = root / "runs" / args.extend / job
        old = json.loads((prior / "result.json").read_text())
        parent = old["config"]
        assert parent["group"] == args.extend and parent["steps"] < args.steps
        assert {k: v for k, v in meta.items() if k not in ("group", "steps", "extend")} == {
            k: v for k, v in parent.items() if k not in ("group", "steps", "extend")
        }
        state = torch.load(prior / "trained.pt", map_location="cpu", weights_only=True)
        assert state["config"] == parent and state["route"] == route
        learner.restore(state)
        learner.uq, learner.ua = state["uq"], state["ua"]
        learner.sync()
        expanded = expand_replay(np.load(prior / "replay.npy"))
        n = len(expanded)
        assert n == parent["steps"] and learner.uq == n * args.utd
        warm_hash = hashlib.sha256(expanded[: args.warm].tobytes()).hexdigest()
        assert warm_hash == old["warm_hash"]
        learner.replay.add(expanded)
        logs, checkpoints = old["episodes"], old["checkpoints"]
        probe = torch.from_numpy(expanded[: args.warm : 5, :STATE].copy())
        with torch.no_grad():
            prior_actor = load_policy(prior / "final.pt")
            assert torch.equal(prior_actor.get_action(probe), learner.cpu.get_action(probe))
        torch.cuda.manual_seed(900 + seed)
        log("extended from", n, learner.uq, learner.ua)
        del expanded, state, prior_actor
    for warm, limit in [(True, args.warm), (False, args.steps)]:
        assert 0 < args.warm < args.steps
        stream = 10_000_000 + seed * 100_000 + (0 if warm else 50_000)
        eps = sum(r["warm"] == warm for r in logs)
        while n < limit:
            sd = stream + eps
            behavior = (None if args.method == "scratch" else frozen) if warm else learner.cpu
            rows = rollout(env, behavior, sd, min(250, limit - n), args.noise)
            learner.replay.add(rows)
            eps += 1
            n += len(rows)
            if not warm:
                learner.train(args.utd * len(rows), args.delay)
                learner.sync()
            elif n == limit:
                initial = learner.replay.data[:n].cpu()
                warm_hash = hashlib.sha256(initial.numpy().tobytes()).hexdigest()
                probe = initial[::5, :STATE].contiguous()
                if args.method not in ("collector", "scratch"):
                    with torch.no_grad():
                        assert torch.equal(learner.cpu.get_action(probe), frozen.get_action(probe))
                learner.train(args.utd * n, 0)
            logs.append(
                {
                    "t": n,
                    "seed": sd,
                    "warm": warm,
                    "steps": len(rows),
                    "score": float(rows[:, STATE + 2].sum()),
                    "contact_steps": int(rows[:, -1].sum()),
                }
            )
            if n == limit or (not warm and (n - len(rows)) // 5000 < n // 5000):
                with torch.no_grad():
                    acts = learner.cpu.get_action(probe)
                    ref = frozen.get_action(probe)
                    info = {
                        "step": n,
                        "uq": learner.uq,
                        "ua": learner.ua,
                        "losses": learner.losses(),
                        "drift": float((acts - ref).square().mean().sqrt()),
                        "saturated": float((acts.abs() >= 0.99).float().mean()),
                        "mean_score": float(np.mean([r["score"] for r in logs[-50:]])),
                    }
                    if isinstance(learner.cpu, Routes) and learner.cpu.base is not None:
                        _, g, r = learner.cpu.components(probe)
                        info.update(
                            goal_rms=float((g[:, :2] - base.goal.cpu()[:2]).square().mean().sqrt()),
                            correction_rms=float(r.square().mean().sqrt()),
                        )
                        assert all(
                            torch.equal(v, frozen.actor.state_dict()[k])
                            for k, v in learner.cpu.base.state_dict().items()
                        )
                checkpoints.append(info)
                log(job, info)
                name = "final" if n == args.steps else f"actor_{n}"
                if not warm:
                    save(
                        {"actor": learner.cpu.state_dict(), "route": route, "step": n, "config": meta},
                        out / f"{name}.pt",
                    )
                if n < args.steps and (warm or n // 5000 in (3, 5)):
                    save(
                        dict(
                            learner.weights(),
                            episodes=logs,
                            checkpoints=checkpoints,
                            replay=learner.replay.data[:n],
                            warm_hash=warm_hash,
                            cuda_rng=torch.cuda.get_rng_state(),
                        ),
                        resume,
                    )
                write_json(out / "progress.json", checkpoints)
    env.close()
    assert learner.replay.count == args.steps and learner.uq == args.steps * args.utd
    assert learner.ua > 0 and all(int(st["step"]) == learner.ua for st in learner.ao.state.values())
    assert all(int(st["step"]) == learner.uq for st in learner.qo.state.values())
    assert all(torch.isfinite(p).all() for m in learner.models.values() for p in m.parameters())
    with torch.no_grad():
        assert torch.equal(load_policy(out / "final.pt").get_action(probe), acts)
    # Compact trajectory record. Histories reconstruct from these rows and reset flags.
    x = learner.replay.data.cpu().numpy()
    np.save(out / "replay.npy", np.c_[x[:, :32], x[:, STATE : STATE + 36], x[:, -2:]])
    save(dict(learner.weights(), route=route, config=meta), out / "trained.pt")
    result = {
        "config": meta,
        "host": socket.gethostname(),
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "seconds": time.monotonic() - start,
        "max_memory": torch.cuda.max_memory_allocated(),
        "warm_hash": warm_hash,
        "checkpoints": checkpoints,
        "episodes": logs,
        "final_sha256": digest(out / "final.pt"),
    }
    write_json(out / "result.json", result)
    resume.unlink(missing_ok=True)
    log("done", job, n, learner.uq, learner.ua, result["seconds"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--extract", type=Path, help="Export only deterministic member zero, then exit")
    p.add_argument("--method", choices=METHODS)
    p.add_argument("--target", choices=TARGETS)
    p.add_argument("--group", default="primary")
    p.add_argument("--extend", help="Restore optimizer, targets and replay from this completed group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=40000)
    p.add_argument("--warm", type=int, default=5000)
    p.add_argument("--utd", type=int, default=1)
    p.add_argument("--delay", type=int, default=4)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--q-lr", type=float, default=0.001)
    p.add_argument("--gamma", type=float, default=0.975)
    p.add_argument("--smoothing", type=float, default=0.1)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--scale", type=float, default=0.15)
    p.add_argument("--goal-scale", type=float, default=1.0)
    p.add_argument("--no-history", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.extract:
        args.root.mkdir(parents=True, exist_ok=True)
        actor = crl_actor(args.extract, head=0)
        save({"actor_type": "DirectCRL", "actor": actor.state_dict()}, args.root / "base.pt")
        return
    if not args.target or not args.method:
        p.error("--target and --method are required for training")
    log(socket.gethostname(), torch.cuda.get_device_name(), args)
    train(args)


if __name__ == "__main__":
    main()
