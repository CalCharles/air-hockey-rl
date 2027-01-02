"""jg0 CRL under +-25 % domain randomization, optionally with a dynamics context vector (spec section 11.1).

Same harness schedule as train_jg0.py (which is left unchanged): ``lanes`` x ``round_steps`` transitions per round,
then ``updates_per_round`` jg0 updates from a FIFO replay; hindsight goals from jg0's episode-truncated geometric
sampler; jg0's lane rule for acting; 5 x 7 lattice goals for evaluation. One process: learner, encoder, replay
and acting on one GPU; Box2D lanes in CPU worker processes. Run several of these side by side under CUDA MPS.

What is new (all behind config keys; ``context.source: none`` is the baseline arm):

  * DR (scripts/goal_conditioned_rl/dr_params.py): each lane draws one parameter set (10 physics parameters,
    +-25 %) per ROUND and keeps it across its episode resets: env instance = (lane, round). Training draws reject
    a ball around every holdout point (val / test sets), so the holdout sets are never trained on.
  * Pre-roll: the first ``preroll_steps`` (= T) steps of every lane in every round use uniform random actions
    (reward-free; every arm, for equal data). They are the context from which the lane's h is inferred.
  * context.source:
        none     no context (baseline)
        encoder  h = mu of f_dyn on the instance's pre-roll transitions (context_encoder.py), trained only by its
                 own next-state prediction loss on the replay's instances; h enters jg0 through stop_gradient.
        oracle   the true DR parameters, relative to the centre in units of the DR scale (10 dims).
    context.condition: critic (phi(s, a, h) only) | actor_critic (phi(s, a, h) and pi(a | s, h, g)). Never psi(g).
  * During training, before every scan chunk of CRL updates, the encoder takes its share of updates and the
    critic's h table (one h per replay instance, from its pre-roll rows) is recomputed with the current encoder.
  * Eval: each (parameter set, goal, launch) item runs a T-step reward-free random pre-roll in its own instance
    (-> h), then the env is reset with the launch seed and the policy runs ``eval_horizon`` steps toward the goal.
    During training: val_id (16 sets) and the first 16 ood_all sets; best checkpoint by val_id hit10.
    At the end: best and final policy on test_id (64), ood_all (64), ood_axis (19) and nominal.
  * Sim2sim curves (``sim2sim_targets``: configs/crl/sim2sim/targets.json, plan 2026-12-09_06-51): every periodic
    eval also runs the train curve (``train_curve_sets`` fixed environments drawn from the training distribution)
    and one test curve per adaptation setting: s1_id / s1_ood (clean sim) and s2 (noisy sim, its own small env
    pool). The s1_id and s2 targets are added to the holdout points, so training never samples near them.
    ``final_groups`` picks the final-eval groups. ``checkpoint_every_rounds: 0`` saves only best_policy and
    final_policy. ``early_stop.min_delta`` (> 0) switches early stopping to a plateau rule on val_id hit10: the
    patience window restarts only when hit10 exceeds the value at the last restart by more than min_delta.
  * Goal regions (2027-01-01, zero-shot experiment): ``goal_region: upper | below`` (train_jg0.GOAL_REGIONS) sets
    the commanded goals of collection and, with ``eval_goals: uniform``, of evaluation (``eval_goal_count`` fixed
    uniform goals); ``eval_distinct_launches: true`` gives each eval item its own launch seed; ``select_metric:
    stop`` selects the best checkpoint and runs the plateau rule on val_id stop instead of hit10. Eval-only floors:
    ``eval_policy: zero`` and ``eval_command_region``. ``train_goal_eval: true`` adds a train-performance curve
    (group train_goals: the val_id env sets on goals commanded in the latest training round). All default to the
    previous behaviour.

Run:  .venv/bin/python -m scripts.goal_conditioned_rl.train_jg0_dr --config configs/crl/jg0_dr_context/<arm>.yaml \
          --seed 0 [--run-dir ...] [--set key=value ...]
Batch: scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
OBS_STATE_DIM, ACTION_DIM, GOAL_DIM, FRAME_DIM = 32, 2, 4, 6
RADIUS, STILL_SPEED = 0.10, 0.10  # = train_jg0 / eval_crl


def newest_frame(obs):
    o = np.asarray(obs, np.float32).reshape(-1)
    return np.concatenate([o[12:15], o[27:30]])


# ---------------------------------------------------------------------------------------------------- env worker
def env_worker(conn, worker_id, n_lanes, seed, sim_overrides, latency, max_timesteps, preroll_steps,
               goal_region="upper"):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import sys

    sys.path.insert(0, str(REPO))
    from airhockey.airhockey_base import get_box2d_simulator_fn
    from scripts.goal_conditioned_rl.crl_env import load_sim_config, make_env, policy_state, puck_goal
    from scripts.goal_conditioned_rl.train_jg0 import sample_goals

    sim_fn = get_box2d_simulator_fn()
    cfg = load_sim_config(max_timesteps=max_timesteps)
    for k, v in (sim_overrides or {}).items():
        cfg["simulator_params"][k] = v
    rng = np.random.default_rng([seed, 7, worker_id])
    n = n_lanes
    envs = [make_env(cfg, int(rng.integers(2**31)), latency) for _ in range(n)]
    eval_envs = []

    def set_params(env, params):
        """Rebuild the simulator with new physics, as AirHockeyBaseEnv.reset does under domain_random."""
        for k, v in params.items():
            setattr(env.simulator_params, k, float(v))
        env.simulator = sim_fn.from_dict(vars(env.simulator_params))
        env.render_length, env.render_width = env.simulator.render_length, env.simulator.render_width
        env.render_masks, env.ppm = env.simulator.render_masks, env.simulator.ppm

    obs = [None] * n
    last = np.zeros((n, ACTION_DIM), np.float32)
    goals = np.zeros((n, GOAL_DIM), np.float32)
    goal_pool = None  # optional fixed set of commanded goals (adapt_jg0_dr.py); None = uniform over goal_region
    buf = [None] * n
    done_eps, stats = [], []
    track = np.zeros((n, 2))

    def new_episode(i):
        o, _ = envs[i].reset(seed=int(rng.integers(2**31)))
        obs[i] = o
        last[i] = 0.0
        goals[i] = (sample_goals(rng, 1, goal_region)[0] if goal_pool is None
                    else goal_pool[rng.integers(len(goal_pool))])
        buf[i] = ([], [], [])
        track[i] = (np.inf, 0.0)

    def close_episode(i, terminated):
        s, a, g = buf[i]
        if s:
            done_eps.append((np.stack(s), np.stack(a), np.stack(g), i))
            stats.append((len(s), float(track[i, 0]), float(track[i, 1]), bool(terminated),
                          tuple(float(v) for v in goals[i])))  # [4] = the episode's commanded goal
        buf[i] = None

    def states():
        return np.stack([policy_state(obs[i], last[i]) for i in range(n)]).astype(np.float32)

    ev = None
    while True:
        cmd, payload = conn.recv()
        if cmd == "set_goal_pool":
            goal_pool = None if payload is None else np.asarray(payload, np.float32)
            conn.send("ok")
        elif cmd == "start_round":
            done_eps.clear()
            stats.clear()
            for i in range(n):
                set_params(envs[i], payload[i])
                new_episode(i)
            conn.send((states(), goals.copy()))
        elif cmd == "begin_record":  # pre-roll over: CRL episodes start here (env not reset)
            for i in range(n):
                buf[i] = ([], [], [])
                track[i] = (np.inf, 0.0)
            conn.send("ok")
        elif cmd == "step":
            actions, record = payload
            sn = np.zeros((n, FRAME_DIM), np.float32)
            for i in range(n):
                s = policy_state(obs[i], last[i])
                a = np.clip(actions[i], -1.0, 1.0).astype(np.float32)
                o, _, term, trunc, _ = envs[i].step(a)
                sn[i] = newest_frame(o)
                pg = puck_goal(envs[i])
                if record:
                    buf[i][0].append(s)
                    buf[i][1].append(a)
                    buf[i][2].append(pg)
                    d = float(np.linalg.norm(pg[:2] - goals[i, :2]))
                    track[i, 0] = min(track[i, 0], d)
                    if d < RADIUS and float(np.linalg.norm(pg[2:])) < STILL_SPEED:
                        track[i, 1] = 1.0
                obs[i] = o
                last[i] = a
                if term or trunc:
                    close_episode(i, term)
                    new_episode(i)
            conn.send((states(), goals.copy(), sn))
        elif cmd == "finish_round":
            for i in range(n):
                close_episode(i, False)
            s = np.concatenate([e[0] for e in done_eps])
            a = np.concatenate([e[1] for e in done_eps])
            g = np.concatenate([e[2] for e in done_eps])
            rem = np.concatenate([np.arange(len(e[0]), 0, -1) for e in done_eps]).astype(np.int32)
            lane = np.concatenate([np.full(len(e[0]), e[3]) for e in done_eps]).astype(np.int32)
            conn.send(((s, a, g, rem, lane), list(stats)))
            done_eps.clear()
            stats.clear()
        elif cmd == "eval_start":
            items, horizon, n_q = payload  # items: (goal, launch_seed, params, preroll_seed)
            m = len(items)
            while len(eval_envs) < m:
                eval_envs.append(make_env(cfg, 900_000 + 1000 * worker_id + len(eval_envs), latency))
            T = preroll_steps
            pre = dict(s=np.zeros((m, T, OBS_STATE_DIM), np.float32), a=np.zeros((m, T, ACTION_DIM), np.float32),
                       sn=np.zeros((m, T, FRAME_DIM), np.float32))
            ev = dict(obs=[], last=np.zeros((m, ACTION_DIM), np.float32),
                      goals=np.stack([it[0] for it in items]).astype(np.float32), alive=np.ones(m, bool),
                      min_d=np.full(m, np.inf), stop=np.zeros(m), steps=np.zeros(m, int), within=np.zeros(m),
                      dropped=np.zeros(m, bool), qs=np.zeros((m, n_q, OBS_STATE_DIM), np.float32),
                      qa=np.zeros((m, n_q, ACTION_DIM), np.float32), qsn=np.zeros((m, n_q, FRAME_DIM), np.float32),
                      qv=np.zeros((m, n_q), np.float32), n_q=n_q)
            for j, (g, launch_seed, params, pre_seed) in enumerate(items):
                e = eval_envs[j]
                set_params(e, params)
                prng = np.random.default_rng(int(pre_seed))
                o, _ = e.reset(seed=int(pre_seed))
                la = np.zeros(ACTION_DIM, np.float32)
                for t in range(T):
                    a = prng.uniform(-1, 1, ACTION_DIM).astype(np.float32)
                    pre["s"][j, t] = policy_state(o, la)
                    pre["a"][j, t] = a
                    o, _, term, trunc, _ = e.step(a)
                    pre["sn"][j, t] = newest_frame(o)
                    la = a
                    if term or trunc:
                        o, _ = e.reset(seed=int(prng.integers(2**31)))
                        la = np.zeros(ACTION_DIM, np.float32)
                o, _ = e.reset(seed=int(launch_seed))
                ev["obs"].append(o)
            conn.send((np.stack([policy_state(ev["obs"][i], ev["last"][i]) for i in range(m)]).astype(np.float32),
                       pre))
        elif cmd == "eval_step":
            actions = payload
            for i in range(len(ev["obs"])):
                if not ev["alive"][i]:
                    continue
                e = eval_envs[i]
                a = np.clip(actions[i], -1.0, 1.0).astype(np.float32)
                k = ev["steps"][i]
                if k < ev["n_q"]:
                    ev["qs"][i, k] = policy_state(ev["obs"][i], ev["last"][i])
                    ev["qa"][i, k] = a
                o, _, term, trunc, _ = e.step(a)
                if k < ev["n_q"]:
                    ev["qsn"][i, k] = newest_frame(o)
                    ev["qv"][i, k] = 1.0
                pg = puck_goal(e)
                d = float(np.linalg.norm(pg[:2] - ev["goals"][i, :2]))
                ev["min_d"][i] = min(ev["min_d"][i], d)
                ev["within"][i] += d < RADIUS
                if d < RADIUS and float(np.linalg.norm(pg[2:])) < STILL_SPEED:
                    ev["stop"][i] = 1.0
                ev["steps"][i] += 1
                ev["obs"][i] = o
                ev["last"][i] = a
                if term or trunc:
                    ev["alive"][i] = False
                    ev["dropped"][i] = bool(term)
            conn.send(np.stack([policy_state(ev["obs"][i], ev["last"][i])
                                for i in range(len(ev["obs"]))]).astype(np.float32))
        elif cmd == "eval_finish":
            conn.send({k: ev[k] for k in ("min_d", "stop", "steps", "within", "dropped", "qs", "qa", "qsn", "qv")})
            ev = None
        elif cmd == "close":
            for e in envs + eval_envs:
                e.close()
            conn.close()
            return


class EnvPool:
    def __init__(self, n_workers, lanes, seed, sim_overrides, latency, max_timesteps, preroll_steps,
                 goal_region="upper"):
        ctx = mp.get_context("spawn")
        self.groups = np.array_split(np.arange(lanes), n_workers)
        self.conns, self.procs = [], []
        for w, ids in enumerate(self.groups):
            a, b = ctx.Pipe()
            p = ctx.Process(target=env_worker, args=(b, w, len(ids), seed, sim_overrides, latency, max_timesteps,
                                                     preroll_steps, goal_region), daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)

    def _all(self, cmd, payloads=None):
        for i, c in enumerate(self.conns):
            c.send((cmd, None if payloads is None else payloads[i]))
        return [c.recv() for c in self.conns]

    def start_round(self, lane_params):
        out = self._all("start_round", [[lane_params[i] for i in ids] for ids in self.groups])
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def step(self, actions, record=True):
        out = self._all("step", [(actions[ids], record) for ids in self.groups])
        return tuple(np.concatenate([o[k] for o in out]) for k in range(3))

    def begin_record(self):
        self._all("begin_record")

    def set_goal_pool(self, goals):
        self._all("set_goal_pool", [goals] * len(self.conns))

    def finish_round(self):
        out = self._all("finish_round")
        parts = []
        for w, o in enumerate(out):
            s, a, g, rem, lane = o[0]
            parts.append((s, a, g, rem, self.groups[w][lane]))  # worker-local lane -> global lane
        data = tuple(np.concatenate([p[k] for p in parts]) for k in range(5))
        return data, [s for o in out for s in o[1]]

    def evaluate(self, h_fn, act_fn, items, horizon, n_q):
        """items: (goal, launch_seed, params dict, preroll_seed). h_fn(pre) -> [N, ctx]; act_fn(obs, goals)."""
        split = np.array_split(np.arange(len(items)), len(self.conns))
        used = [(c, ids) for c, ids in zip(self.conns, split) if len(ids)]
        for c, ids in used:
            c.send(("eval_start", ([items[i] for i in ids], horizon, n_q)))
        outs = [c.recv() for c, _ in used]
        states = np.concatenate([o[0] for o in outs])
        pre = {k: np.concatenate([o[1][k] for o in outs]) for k in ("s", "a", "sn")}
        h = h_fn(pre)
        goals = np.stack([it[0] for it in items]).astype(np.float32)
        for _ in range(horizon):
            actions = act_fn(np.concatenate([states, h], -1), goals)
            for c, ids in used:
                c.send(("eval_step", actions[ids]))
            states = np.concatenate([c.recv() for c, _ in used])
        for c, _ in used:
            c.send(("eval_finish", None))
        res = [c.recv() for c, _ in used]
        out = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
        out["pre"], out["h"] = pre, h
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=10)


# ----------------------------------------------------------------------------------------------------------- main
def parse_set(pairs):
    out = {}
    for p in pairs or []:
        k, v = p.split("=", 1)
        v = yaml.safe_load(v)
        if isinstance(v, str):  # YAML 1.1 reads '3e-4' as a string
            try:
                v = float(v)
            except ValueError:
                pass
        out[k] = v
    return out


def deep_set(d, dotted, v):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = v


def load_config(path, sets):
    cfg = yaml.safe_load(Path(path).read_text())
    if "base" in cfg:  # one level of inheritance
        base = yaml.safe_load((Path(path).parent / cfg.pop("base")).read_text())

        def merge(a, b):
            for k, v in b.items():
                a[k] = merge(a.get(k, {}), v) if isinstance(v, dict) and isinstance(a.get(k), dict) else v
            return a
        cfg = merge(base, cfg)
    for k, v in sets.items():
        deep_set(cfg, k, v)
    return cfg


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--set", nargs="*", default=[], help="config overrides, dotted keys: context.encoder.lr=3e-4")
    a = p.parse_args()

    cfg = load_config(a.config, parse_set(a.set))
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import sys

    sys.path.insert(0, str(REPO))
    import flax
    import jax
    import jax.numpy as jnp

    from scripts.goal_conditioned_rl import jg0_ctx
    from scripts.goal_conditioned_rl.context_encoder import ContextModel, delta_inv_scale
    from scripts.goal_conditioned_rl.crl_env import load_sim_config
    from scripts.goal_conditioned_rl.dr_params import DRSpace
    from scripts.goal_conditioned_rl.train_jg0 import lattice_goals, sample_goals

    total = int(cfg["total_steps"])
    lanes, R = int(cfg["lanes"]), int(cfg["round_steps"])
    upr, chunk = int(cfg["updates_per_round"]), int(cfg["update_chunk"])
    n_chunks = upr // chunk
    assert upr % chunk == 0
    N = int(cfg["replay_size"])
    T = int(cfg["preroll_steps"])
    # pre-roll transitions feed the encoder only (default): with them in the CRL replay learning was slower
    # (no-DR check, notes 2026-11-29_21-00). CRL rows per round = lanes * (R - T).
    preroll_in_replay = bool(cfg.get("preroll_in_replay", False)) or T == 0
    rows_per_round = lanes * (R if preroll_in_replay else R - T)
    groups_ = -(-N // rows_per_round)  # rounds (partly) present in the replay; instance slots rotate over them
    I = groups_ * lanes
    ctx_cfg = cfg.get("context", {}) or {}
    source = ctx_cfg.get("source", "none")
    condition = ctx_cfg.get("condition", "critic")
    assert source in ("none", "encoder", "oracle") and condition in ("critic", "actor_critic")
    run = Path(a.run_dir or f"runs/crl/jg0_dr_context/{cfg['name']}_s{a.seed}")
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = open(run / "train.log", "a")
    try:  # live TensorBoard: tensorboard --logdir <run-dir>/tb
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:  # the JAX-only env (no torch): same writer API
        from tensorboardX import SummaryWriter

    tb = SummaryWriter(str(run / "tb"))
    TB_GROUP = (("enc_", "encoder/"), ("h_", "context/"), ("collect_", "collect/"), ("t_", "time/"),
                ("gpu_", "time/"))

    def tb_write(d):
        step = d.get("steps")
        if step is None:
            return
        if d.get("eval"):
            prefix = "eval/"
        elif "round" in d:
            prefix = None
        else:
            return
        for k, v in d.items():
            if k in ("round", "steps", "eval", "random"):
                continue
            if isinstance(v, dict):  # per-parameter probe R^2
                for kk, vv in v.items():
                    tb.add_scalar(f"context/{k}/{kk}", vv, step)
                continue
            if not isinstance(v, (int, float)) or isinstance(v, bool):
                continue
            if prefix:
                name = prefix + k
            else:
                name = next((g + k for p_, g in TB_GROUP if k.startswith(p_)), None) or (
                    "crl/" + k if k in ("critic_loss", "actor_loss", "alpha", "entropy", "q", "logsumexp",
                                        "skipped_update", "skipped_updates") else "collect/" + k)
            tb.add_scalar(name, v, step)
        tb.flush()

    def emit(d):
        line = json.dumps(d)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()
        try:
            tb_write(d)
        except Exception as e:  # noqa: BLE001 - never let logging kill a run
            print(f"tensorboard write failed: {e}", flush=True)

    # ---------------------------------------------------------------------------------------- DR + eval sets
    sim_params = load_sim_config()["simulator_params"]
    sim_params.update(cfg.get("sim_overrides") or {})
    dr_cfg = cfg.get("dr", {}) or {}
    feas_cfg = dr_cfg.get("feasibility") or None
    feasible_fn = None
    if feas_cfg:  # physics probes (dr_feasibility.py) keep only feasible OOD sets
        from scripts.goal_conditioned_rl import dr_feasibility

        def feasible_fn(dicts):
            res = dr_feasibility._pool_map(dr_feasibility.probe, list(dicts), 32)
            return [r["mobility"] >= float(feas_cfg["min_mobility"]) and r["reach"] <= float(feas_cfg["max_reach"])
                    for r in res]
    s2s = json.loads((REPO / cfg["sim2sim_targets"]).read_text()) if cfg.get("sim2sim_targets") else None
    s2s_vals = {}  # setting -> [n, 10] target values (PARAMS order)
    if s2s:
        from scripts.goal_conditioned_rl.dr_params import PARAMS
        for sname, sv in s2s["settings"].items():
            s2s_vals[sname] = np.array([[float(t[k]) for k in PARAMS] for t in sv["targets"].values()])
    holdout = np.concatenate([s2s_vals[k] for k in ("s1_id", "s2") if k in s2s_vals]) if s2s_vals else None
    space = DRSpace(sim_params, scale=float(dr_cfg.get("scale", 0.25)),
                    excluded_fraction=float(dr_cfg.get("excluded_fraction", 0.15)),
                    ranges=dr_cfg.get("ranges") or None, feasible_fn=feasible_fn, extra_holdout=holdout)
    if cfg.get("eval_targets"):  # {name: {param: value}}: extra final-eval group (e.g. the specialists' envs)
        space.set_targets(cfg["eval_targets"])
    space.dump(run / "dr_sets.json")
    sets = space.eval_sets()
    noisy_groups = set()
    if s2s:  # train curve (fixed across seeds and arms) + one test curve per setting
        sets["train_envs"] = space.sample_train(np.random.default_rng(424242), int(cfg.get("train_curve_sets", 16)))
        for sname, v in s2s_vals.items():
            sets[sname] = v
            if s2s["settings"][sname]["sim"] == "noisy":
                noisy_groups.add(sname)
        with open(run / "dr_sets.json") as f_:
            dd = json.load(f_)
        dd["sets"].update({k: sets[k].tolist() for k in ["train_envs", *s2s_vals]})
        dd["sim2sim_target_names"] = {k: list(v["targets"]) for k, v in s2s["settings"].items()}
        (run / "dr_sets.json").write_text(json.dumps(dd, indent=1))
    curve_groups = ["train_envs", *s2s_vals] if s2s else []
    rng_dr = np.random.default_rng([a.seed, 31])

    # ------------------------------------------------------------------------------------- encoder / context
    cm = None
    if source == "encoder":
        cm = ContextModel(dict(ctx_cfg.get("encoder", {}) or {}, context_len=T))
        enc_state = cm.init(a.seed + 777)
        ctx_dim = int(cm.c["latent_dim"])
        enc_upc = int(cm.c["updates_per_round"]) // n_chunks
    elif source == "oracle":
        ctx_dim = space.dim
    else:
        ctx_dim = 0
    lcfg = jg0_ctx.make_config(dict(cfg.get("jg0_overrides") or {}, ensemble_collection_lanes=lanes), ctx_dim,
                               ctx_critic=True, ctx_actor=(condition == "actor_critic"),
                               matmul_precision=cfg.get("matmul_precision", "highest"))
    learner = jg0_ctx.build(a.seed, lcfg)
    if cfg.get("init_policy"):  # e.g. evaluate an existing policy: --set init_policy=<msgpack> total_steps=0
        from scripts.goal_conditioned_rl import jg0
        cls = jg0_ctx.CtxLearner if ctx_dim else jg0.Learner  # a plain jg0 checkpoint has no ctx fields
        learner = cls.load(cfg["init_policy"])
    if cfg.get("init_encoder") and cm is not None:  # the encoder saved with init_policy (<stem>_encoder.msgpack)
        st = flax.serialization.msgpack_restore(Path(cfg["init_encoder"]).read_bytes())
        enc_state = flax.serialization.from_state_dict(enc_state, st)
    learner = jax.device_put(learner, jax.devices()[0])
    emit(dict(start=True, name=cfg["name"], seed=a.seed, source=source, condition=condition, ctx_dim=ctx_dim,
              instances=I, r_excl=space.r_excl, matmul_precision=lcfg["matmul_precision"],
              encoder=None if cm is None else {k: (list(v) if isinstance(v, tuple) else v) for k, v in cm.c.items()}))

    # --------------------------------------------------------------------------------------------- buffers
    replay = dict(observations=jnp.zeros((N, OBS_STATE_DIM), jnp.float32),
                  actions=jnp.zeros((N, ACTION_DIM), jnp.float32),
                  next_goal_observations=jnp.zeros((N, GOAL_DIM), jnp.float32),
                  remaining=jnp.ones((N,), jnp.int32), inst=jnp.zeros((N,), jnp.int32))
    ebuf = dict(s=jnp.zeros((I, R, OBS_STATE_DIM), jnp.float32), a=jnp.zeros((I, R, ACTION_DIM), jnp.float32),
                sn=jnp.zeros((I, R, FRAME_DIM), jnp.float32)) if cm is not None else None
    inst_params = np.zeros((I, space.dim))
    oracle_table = jnp.zeros((I, space.dim if source == "oracle" else 0), jnp.float32)
    written = 0

    @jax.jit
    def insert(rep, slots, s, a_, g, r, ins):
        return dict(observations=rep["observations"].at[slots].set(s), actions=rep["actions"].at[slots].set(a_),
                    next_goal_observations=rep["next_goal_observations"].at[slots].set(g),
                    remaining=rep["remaining"].at[slots].set(r), inst=rep["inst"].at[slots].set(ins))

    @jax.jit
    def insert_inst(eb, slot0, s, a_, sn):
        return {k: jax.lax.dynamic_update_slice_in_dim(eb[k], v, slot0, 0) for k, v in
                (("s", s), ("a", a_), ("sn", sn))}

    gamma, B = float(cfg["gamma"]), int(cfg["batch_size"])

    def sample(rep, htab, key, size):  # = jg0.sample_replay (same RNG use), plus the context column
        key, rows_key, future_key = jax.random.split(key, 3)
        rows = jax.random.randint(rows_key, (B,), 0, size)
        remaining = rep['remaining'][rows]
        u = jax.random.uniform(future_key, (B,), minval=1e-8, maxval=1.)
        log_d = jnp.log(jnp.asarray(max(gamma, 1e-8), jnp.float32))
        offset = jnp.floor(jnp.log1p(u * jnp.expm1(remaining * log_d)) / log_d)
        offset = jnp.clip(offset.astype(jnp.int32), 0, remaining - 1)
        slots = (rows + offset) % rep['observations'].shape[0]
        goals = rep['next_goal_observations'][slots]
        obs = jnp.concatenate([rep['observations'][rows], htab[rep['inst'][rows]]], -1)
        return key, dict(observations=obs, actions=rep['actions'][rows], value_goals=goals, actor_goals=goals)

    @jax.jit
    def train_chunk(learner, rep, htab, key, size):
        def body(c, _):
            learner, key = c
            key, batch = sample(rep, htab, key, size)
            learner, info = learner.update(batch)
            return (learner, key), info
        (learner, key), info = jax.lax.scan(body, (learner, key), None, length=chunk)
        return learner, key, jax.tree_util.tree_map(jnp.mean, info)

    # ------------------------------------------------------------------------------------------ context fns
    def lane_context(pre_s, pre_a, pre_sn, params_rel):
        """h per lane / eval item from its pre-roll ([N, T, ...]) or the oracle."""
        if source == "encoder":
            outs = []
            for i in range(0, len(pre_s), 4096):
                mu, _ = cm.mu_logstd(enc_state, jnp.asarray(pre_s[i:i + 4096]), jnp.asarray(pre_a[i:i + 4096]),
                                     jnp.asarray(pre_sn[i:i + 4096]))
                outs.append(np.asarray(mu))
            return np.concatenate(outs).astype(np.float32)
        if source == "oracle":
            return np.asarray(params_rel, np.float32)
        return np.zeros((len(pre_s), 0), np.float32)

    def critic_table(key):
        if source == "encoder":
            return cm.h_table(enc_state, ebuf, key)
        return oracle_table

    # ------------------------------------------------------------------------------------------------ eval
    # eval goals: the 5 x 7 lattice over the upper half (default), or ``eval_goals: uniform``: ``eval_goal_count``
    # goals drawn uniformly over ``goal_region`` with a fixed seed (the same set for every run and seed).
    # ``eval_distinct_launches: true`` gives every (set, launch, goal) item its own launch seed; by default every
    # item of launch l starts from launch seed 900_000 + l, so e.g. the 64 near-identical test_id copies of a
    # specialist's target replay one initial condition per goal.
    goal_region = str(cfg.get("goal_region", "upper"))
    if str(cfg.get("eval_goals", "lattice")) == "uniform":
        lattice = sample_goals(np.random.default_rng(int(cfg.get("eval_goal_seed", 20270101))),
                               int(cfg.get("eval_goal_count", 35)), goal_region)
    else:
        assert goal_region == "upper", "the lattice covers the upper half only: use eval_goals: uniform"
        lattice = lattice_goals(int(cfg.get("lattice_rows", 5)), int(cfg.get("lattice_cols", 7)))
    distinct_launches = bool(cfg.get("eval_distinct_launches", False))
    # checkpoint selection / plateau metric: hit10 (default) or stop (within 10 cm AND speed < 0.10 m/s)
    select_metric = str(cfg.get("select_metric", "hit10"))
    assert select_metric in ("hit10", "stop")
    # eval-only floors (use with init_policy, total_steps: 0): eval_policy: zero (do-nothing), or
    # eval_command_region: upper (the policy is commanded a goal from that region; success is scored on the item's
    # goal from goal_region)
    eval_policy = str(cfg.get("eval_policy", "learner"))
    eval_command_region = cfg.get("eval_command_region") or None
    eval_h = int(cfg.get("eval_horizon", 600))
    n_q = int(cfg.get("eval_queries", 128))
    group_seed = dict(val_id=1, test_id=2, ood_all=3, ood_axis=4, nominal=5, targets=6, train_envs=7, s1_id=8,
                      s1_ood=9, s2=10, train_goals=11)
    # ``train_goal_eval: true``: every periodic eval also runs the val_id env sets on ``eval_goal_count`` goals drawn
    # from the goals COMMANDED in the latest training round (group train_goals = the train-performance curve);
    # val_id keeps the fixed pre-drawn goals (the validation curve, identical for every seed).
    train_goal_eval = bool(cfg.get("train_goal_eval", False))
    goal_sets = {}  # group -> goals overriding ``lattice`` in make_items

    def make_items(group, values, launches):
        items, meta = [], []
        G = goal_sets.get(group, lattice)
        for si, v in enumerate(values):
            pd = space.as_dicts(v)[0]
            for l in range(launches):
                pre_seed = 500_000 + 10_000 * group_seed[group] + 10 * si + l
                for gi, g in enumerate(G):
                    ls = (10_000_000 * group_seed[group] + 10_000 * (100 * si + l) + gi  # l < 100, goals < 10^4
                          if distinct_launches else 900_000 + l)
                    items.append((g, ls, pd, pre_seed))
                    meta.append((si, l, gi))
        return items, np.array(meta)

    def run_eval(groups, launches, tag, pool_=None):
        """groups: name -> values; launches: int or {name: int}. Returns summary dict (and per-item arrays)."""
        pool_ = pool_ or pool
        nl = (lambda g: int(launches[g])) if isinstance(launches, dict) else (lambda g: int(launches))
        items, metas, owners = [], [], []
        for gname, vals in groups.items():
            it, me = make_items(gname, vals, nl(gname))
            items += it
            metas.append(me)
            owners += [gname] * len(it)
        owners = np.array(owners)
        rel_all = np.array([space.rel([it[2][k] for k in space.names]) for it in items])
        act = lambda o, g: np.asarray(learner.sample_actions(jnp.asarray(o), jnp.asarray(g)))
        if eval_policy == "zero":  # do-nothing floor: action 0 = hold the current PID target
            act = lambda o, g: np.zeros((len(o), ACTION_DIM), np.float32)
        elif eval_command_region:  # goal-ignoring floor: command a goal from another region, score the item's goal
            cmd_goals = sample_goals(np.random.default_rng([int(cfg.get("eval_goal_seed", 20270101)), 17]),
                                     len(items), eval_command_region)
            act = lambda o, g: np.asarray(learner.sample_actions(jnp.asarray(o), jnp.asarray(cmd_goals)))
        res = pool_.evaluate(lambda pre: lane_context(pre["s"], pre["a"], pre["sn"], rel_all), act, items, eval_h,
                             n_q)
        if cm is not None:  # per group: own-h vs another set's h (items are set-major within a group)
            own, shuf = np.full(len(items), np.nan), np.full(len(items), np.nan)
            for gname in groups:
                idx = np.where(owners == gname)[0]
                lo, hi = int(idx[0]), int(idx[-1]) + 1
                per_set = len(lattice) * nl(gname)
                step_ = per_set * max(1, 2048 // per_set)
                for i in range(lo, hi, step_):
                    sl = slice(i, min(i + step_, hi))
                    o_, s_, _ = cm.eval_mse(enc_state, *(jnp.asarray(res["pre"][k][sl]) for k in ("s", "a", "sn")),
                                            jnp.asarray(res["qs"][sl]), jnp.asarray(res["qa"][sl]),
                                            jnp.asarray(res["qsn"][sl]), jnp.asarray(res["qv"][sl]), shift=per_set)
                    own[sl], shuf[sl] = np.asarray(o_), np.asarray(s_)
            res["enc_mse"], res["enc_mse_shuffled_h"] = own, shuf
        out, detail = {}, {}
        for gname in groups:
            m = owners == gname
            meta = np.concatenate(metas)[m]
            hit = res["min_d"][m] < RADIUS
            g = dict(hit10=float(hit.mean()), hit5=float(np.mean(res["min_d"][m] < 0.05)),
                     stop=float(res["stop"][m].mean()), min_dist=float(res["min_d"][m].mean()),
                     dropped=float(res["dropped"][m].mean()), frac_within=float(np.mean(res["within"][m] / eval_h)),
                     n=int(m.sum()))
            n_sets = int(meta[:, 0].max()) + 1
            per_set = [float(hit[meta[:, 0] == si].mean()) for si in range(n_sets)]
            g["hit10_per_set_min"], g["hit10_per_set_std"] = float(np.min(per_set)), float(np.std(per_set))
            if cm is not None:
                g["enc_mse"] = float(np.nanmean(res["enc_mse"][m]))
                g["enc_mse_shuffled_h"] = float(np.nanmean(res["enc_mse_shuffled_h"][m]))
            out[gname] = g
            detail[gname] = dict(hit10_per_set=per_set, min_d=res["min_d"][m].tolist(), meta=meta.tolist(),
                                 dropped=res["dropped"][m].tolist(), stop=res["stop"][m].tolist())
        return out, detail, res

    def run_eval_split(groups, launches, tag):
        """run_eval with the noisy-sim groups on the noisy pool (merged summaries / details)."""
        clean = {k: v for k, v in groups.items() if k not in noisy_groups}
        noisy = {k: v for k, v in groups.items() if k in noisy_groups}
        out, detail, res = run_eval(clean, launches, tag) if clean else ({}, {}, None)
        if noisy:
            o2, d2, _ = run_eval(noisy, launches, tag, pool_=npool)
            out.update(o2)
            detail.update(d2)
        return out, detail, res

    # ------------------------------------------------------------------------------------------------ setup
    pool = EnvPool(int(cfg.get("env_workers", 12)), lanes, a.seed, cfg.get("sim_overrides"),
                   int(cfg.get("action_latency", 0)), int(cfg.get("max_timesteps", 7000)), T, goal_region)
    lane_ids = jnp.arange(lanes, dtype=jnp.int32)
    key = jax.random.PRNGKey(a.seed + 12345)
    rng = np.random.default_rng([a.seed, 99])
    n_val_ood = int(cfg.get("val_ood_sets", 16))
    val_groups = {"val_id": sets["val_id"]}
    if n_val_ood > 0:
        val_groups["ood_all"] = sets["ood_all"][:n_val_ood]
    val_groups.update({k: sets[k] for k in curve_groups})
    curve_launches = int(cfg.get("curve_launches", 2))
    val_launches = {k: (curve_launches if k in s2s_vals else 1) for k in val_groups}
    npool = None
    if noisy_groups:  # small env pool on the noisy sim for the s2 curve / final eval
        nsim = s2s["sims"]["noisy"]
        nw = int(cfg.get("noisy_env_workers", 4))
        npool = EnvPool(nw, nw, a.seed + 100_003, nsim["sim_overrides"], int(nsim["action_latency"]),
                        int(cfg.get("max_timesteps", 7000)), T)
    probe = None  # fixed pre-roll contexts of the val sets for h drift (filled from the first eval)
    probe_prev = None

    def save_ckpt(stem):
        learner.save(run / f"{stem}.msgpack")
        if cm is not None:
            (run / f"{stem}_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(
                flax.serialization.to_state_dict(jax.device_get(enc_state))))

    def h_probe_metrics(htab_np, valid):
        """Linear-probe R^2 of the DR parameters from the critic's h table (50/50 split of the replay instances)."""
        X, Y = htab_np[valid], space.rel(inst_params[valid])
        if len(X) < 40:
            return {}
        idx = np.random.default_rng(0).permutation(len(X))
        tr, te = idx[: len(X) // 2], idx[len(X) // 2:]
        mx, sx = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xa = np.c_[(X - mx) / sx, np.ones(len(X))]
        W = np.linalg.solve(Xa[tr].T @ Xa[tr] + 1.0 * np.eye(Xa.shape[1]), Xa[tr].T @ Y[tr])
        P = Xa[te] @ W
        r2 = 1 - ((P - Y[te]) ** 2).sum(0) / (((Y[te] - Y[te].mean(0)) ** 2).sum(0) + 1e-12)
        varying = space.hi - space.lo > 1e-12  # a fixed parameter has no variance to explain
        return dict(h_probe_r2_mean=float(r2[varying].mean()), h_probe_r2={k: round(float(v), 3) for k, v in
                                                                  zip(space.names, r2)})

    rnd, steps, best, plateau = 0, 0, None, None
    recent_goals = None
    t_start = time.time()
    while steps < total:
        t0 = time.time()
        random_round = steps == 0
        lane_vals = space.sample_train(rng_dr, lanes)
        lane_params = space.as_dicts(lane_vals)
        lane_rel = space.rel(lane_vals).astype(np.float32)
        states, goals = pool.start_round(lane_params)
        S = np.zeros((R, lanes, OBS_STATE_DIM), np.float32)
        A = np.zeros((R, lanes, ACTION_DIM), np.float32)
        SN = np.zeros((R, lanes, FRAME_DIM), np.float32)
        lane_h = np.zeros((lanes, ctx_dim), np.float32)
        for t in range(R):
            if t == T and not preroll_in_replay:
                pool.begin_record()
            if random_round or t < T:
                actions = rng.uniform(-1, 1, (lanes, ACTION_DIM)).astype(np.float32)
            else:
                key, sub = jax.random.split(key)
                actions = np.asarray(learner.sample_actions(jnp.asarray(np.concatenate([states, lane_h], -1)),
                                                            jnp.asarray(goals), sub, 1.0, lane_ids))
            S[t], A[t] = states, actions
            states, goals, SN[t] = pool.step(actions, record=preroll_in_replay or t >= T)
            if t == T - 1 and not random_round:
                sw = lambda x: np.swapaxes(x[:T], 0, 1)
                lane_h = lane_context(sw(S), sw(A), sw(SN), lane_rel)
        (s, a_, g, rem, lane), stats = pool.finish_round()
        assert len(s) == rows_per_round, (len(s), rows_per_round)
        t_collect = time.time() - t0

        # replay rows + instance slots (both rotate together: a round fills exactly lanes * R rows)
        slot0 = (rnd % groups_) * lanes
        slots = jnp.asarray((written + np.arange(len(s))) % N)
        replay = insert(replay, slots, jnp.asarray(s), jnp.asarray(a_), jnp.asarray(g), jnp.asarray(rem),
                        jnp.asarray(slot0 + lane))
        written += len(s)
        inst_params[slot0:slot0 + lanes] = lane_vals
        if source == "oracle":
            oracle_table = oracle_table.at[slot0:slot0 + lanes].set(jnp.asarray(lane_rel))
        if cm is not None:
            ebuf = insert_inst(ebuf, slot0, jnp.asarray(np.swapaxes(S, 0, 1)), jnp.asarray(np.swapaxes(A, 0, 1)),
                               jnp.asarray(np.swapaxes(SN, 0, 1)))
        steps += lanes * R  # env steps, pre-roll included
        rnd += 1
        n_valid = min(rnd * lanes, I)
        size = jnp.int32(min(written, N))

        # training phase: encoder share, critic h table, CRL chunk
        t1 = time.time()
        enc_infos, infos = [], []
        if cm is not None and random_round:
            sflat, snflat = S.reshape(-1, OBS_STATE_DIM), SN.reshape(-1, FRAME_DIM)
            enc_state = enc_state.replace(inv_scale=jnp.asarray(delta_inv_scale(sflat, snflat), jnp.float32))
            if int(cm.c["warmup_updates"]) > 0:
                key, k = jax.random.split(key)
                enc_state, wi = cm.train_scan(enc_state, ebuf, k, jnp.int32(n_valid),
                                              n_steps=int(cm.c["warmup_updates"]))
                emit(dict(encoder_warmup=True, **{k_: round(float(v), 5) for k_, v in wi.items()}))
        key_seed = int(rng.integers(2**31))
        ckey = jax.random.PRNGKey(key_seed)
        for _ in range(n_chunks):
            key, k_enc, k_h = jax.random.split(key, 3)
            if cm is not None and enc_upc > 0:
                enc_state, ei = cm.train_scan(enc_state, ebuf, k_enc, jnp.int32(n_valid), n_steps=enc_upc)
                enc_infos.append(ei)
            htab = critic_table(k_h)
            learner, ckey, info = train_chunk(learner, replay, htab, ckey, size)
            infos.append(info)
        infos = jax.device_get(infos)
        info = {k: float(np.mean([i[k] for i in infos])) for k in infos[0]}
        if enc_infos:
            enc_infos = jax.device_get(enc_infos)
            info.update({k: float(np.mean([i[k] for i in enc_infos])) for k in enc_infos[0]})
        t_train = time.time() - t1

        lens = np.array([x[0] for x in stats])
        mind = np.array([x[1] for x in stats])
        recent_goals = np.array([x[4] for x in stats], np.float32)  # commanded goals of this round's episodes
        rec = dict(round=rnd, steps=steps, episodes=len(stats), ep_len=float(lens.mean()),
                   drop_frac=float(np.mean([x[3] for x in stats])), collect_hit10=float(np.mean(mind < RADIUS)),
                   collect_stop=float(np.mean([x[2] for x in stats])), random=random_round,
                   t_collect=round(t_collect, 1), t_train=round(t_train, 1),
                   hours=round((time.time() - t_start) / 3600, 3),
                   skipped_updates=int(learner.skipped_updates), **{k: round(v, 5) for k, v in info.items()})
        ms = jax.devices()[0].memory_stats() or {}
        rec["gpu_peak_gb"] = round(ms.get("peak_bytes_in_use", 0) / 2**30, 2)
        if source == "encoder":
            htab_np = np.asarray(htab)
            rec.update(h_probe_metrics(htab_np, np.arange(I) < n_valid))
            rec["h_table_norm"] = float(np.linalg.norm(htab_np[:n_valid], axis=1).mean())
            if probe is not None:
                mu, ls = cm.mu_logstd(enc_state, *probe)
                mu = np.asarray(mu)
                rec["h_probe_norm"] = float(np.linalg.norm(mu, axis=1).mean())
                rec["h_probe_spread"] = float(np.mean(np.linalg.norm(mu[:, None] - mu[None], axis=-1)))
                rec["h_probe_sigma"] = float(np.exp(np.asarray(ls)).mean())
                if probe_prev is not None:
                    rec["h_drift"] = float(np.linalg.norm(mu - probe_prev, axis=1).mean())
                    rec["h_drift_rel"] = rec["h_drift"] / max(rec["h_probe_norm"], 1e-8)
                probe_prev = mu
        emit(rec)

        if rnd % int(cfg.get("eval_every_rounds", 4)) == 0 or steps >= total:
            te = time.time()
            out, _, res = run_eval_split(val_groups, val_launches, "val")
            if train_goal_eval and recent_goals is not None:
                pick = np.random.default_rng([a.seed, 11, rnd]).choice(len(recent_goals), len(lattice), replace=False)
                goal_sets["train_goals"] = recent_goals[pick]
                out_tr, _, _ = run_eval({"train_goals": sets["val_id"]}, 1, "train")
                out.update(out_tr)
            if probe is None and cm is not None:  # first launch of each val set's first goal -> fixed probe contexts
                nv = len(sets["val_id"])
                first = np.arange(nv) * len(lattice)
                probe = tuple(jnp.asarray(res["pre"][k][first]) for k in ("s", "a", "sn"))
            ev = dict(eval=True, round=rnd, steps=steps, seconds=round(time.time() - te, 1),
                      **{f"{gk}_{mk}": v for gk, gv in out.items() for mk, v in gv.items()})
            emit(ev)
            score = ((out["val_id"]["stop"], out["val_id"]["hit10"], -out["val_id"]["min_dist"])
                     if select_metric == "stop" else (out["val_id"]["hit10"], -out["val_id"]["min_dist"]))
            if best is None or score > tuple(best["score"]):
                best = dict(score=list(score), round=rnd, steps=steps, val_hit10=out["val_id"]["hit10"],
                            val_stop=out["val_id"]["stop"], ood_hit10=out.get("ood_all", {}).get("hit10"))
                save_ckpt("best_policy")
                emit(dict(new_best=best))
            es = cfg.get("early_stop") or {}
            if es and float(es.get("min_delta", 0)) > 0:  # plateau rule with a renewing patience window
                h10 = out["val_id"][select_metric]
                if plateau is None or h10 > plateau["ref"] + float(es["min_delta"]):
                    plateau = dict(ref=h10, steps=steps)
                    emit(dict(plateau_reset=plateau))
                since = plateau["steps"]
            else:
                since = best["steps"] if es else None
            if es and steps >= float(es.get("min_steps", 0)) and steps - since >= float(es["patience_steps"]):
                emit(dict(early_stopped=True, steps=steps, best_steps=best["steps"], window_start=since, best=best))
                break
        ck_every = int(cfg.get("checkpoint_every_rounds", 20))
        if ck_every > 0 and (rnd % ck_every == 0 or steps >= total):
            save_ckpt(f"policy_{steps // 1_000_000:04d}M")
    save_ckpt("final_policy")
    emit(dict(done=True, steps=steps, rounds=rnd, hours=round((time.time() - t_start) / 3600, 2), best=best))

    # ----------------------------------------------------------------------------------------- final eval
    fg = cfg.get("final_groups") or ["test_id", "ood_all", "ood_axis", "nominal", "targets"]
    final_groups = {k: sets[k] for k in fg if k in sets}
    fl = int(cfg.get("final_launches", 2))
    final = {}
    for tag in ("final", "best"):
        if tag == "best":
            if not (run / "best_policy.msgpack").exists():
                continue
            learner = learner.load(run / "best_policy.msgpack")
            learner = jax.device_put(learner, jax.devices()[0])
            if cm is not None:
                st = flax.serialization.msgpack_restore((run / "best_policy_encoder.msgpack").read_bytes())
                enc_state = flax.serialization.from_state_dict(jax.device_get(enc_state), st)
        te = time.time()
        out, detail, _ = run_eval_split(final_groups, fl, tag)
        final[tag] = dict(summary=out, detail=detail, seconds=round(time.time() - te, 1))
        emit(dict(final_eval=tag, **{f"{gk}_{mk}": v for gk, gv in out.items() for mk, v in gv.items()
                                     if not isinstance(v, list)}))
        for gk, gv in out.items():
            for mk, v in gv.items():
                if isinstance(v, (int, float)):
                    tb.add_scalar(f"final_{tag}/{gk}_{mk}", v, steps)
        tb.flush()
    final["ood_axis_names"] = space.ood_axis_names
    final["target_names"] = space.target_names
    (run / "final_eval.json").write_text(json.dumps(final))
    emit(dict(all_done=True, hours=round((time.time() - t_start) / 3600, 2)))
    pool.close()
    if npool is not None:
        npool.close()


if __name__ == "__main__":
    main()
