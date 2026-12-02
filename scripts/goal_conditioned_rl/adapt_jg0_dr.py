"""Spec section 11.2: parameter-space adaptation of a DR-pretrained CRL policy to one target sim, on a subset of
goals, and what it does to the other goals.

Pretrained policies: the Phase 2 box-A runs (train_jg0_dr.py, runs/crl/jg0_drfeas/<arm>_s<seed>/best_policy.msgpack;
the encoder arms also load best_policy_encoder.msgpack). For each target (a held-out box-A test_id parameter set)
and each gradient-update budget U:

  1. Before: evaluate the pretrained policy in the target sim on the left goals (adapted) and the right goals
     (held out): lattice 5 x 7, left = the 3 columns at y < 0, right = the 3 columns at y > 0 (the middle column is
     not used). ``launches`` launches per goal, each with its own reward-free pre-roll for h (as in pretraining).
  2. Adapt: continue CRL (actor and critic parameters, jg0 update unchanged, Adam state from the checkpoint) on a
     budget of ``budget`` target-sim transitions, pre-roll included:
       * h: one ``preroll_steps`` random pre-roll in the target sim -> h = mu of the FROZEN encoder (encoder arms);
         the oracle arm gets the target's true relative parameters; the baseline no context. Used for collection and
         as the context column of every replay row.
       * collection in ``chunks`` online chunks, ``lanes`` lanes; every episode commands a goal drawn uniformly
         from the 15 left lattice goals; jg0's lane rule / temperature 1 for acting.
       * a fresh replay holding only these transitions; jg0's hindsight sampler (unchanged); U / chunks updates after
         each chunk.
  3. After every chunk: the same evaluation (paired: same launches / pre-roll seeds as before).

    .venv/bin/python -m scripts.goal_conditioned_rl.adapt_jg0_dr --run runs/crl/jg0_drfeas/ctx_critic_s0 \
        --out runs/crl/adapt_11_2/ctx_critic_s0 [--updates 500 2000 8000] [--targets 4]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]


def left_right(lattice):
    """Indices of the left (y < 0) and right (y > 0) 3 columns; the middle column (y = 0) is dropped."""
    y = lattice[:, 1]
    return np.where(y < -1e-6)[0], np.where(y > 1e-6)[0]


def pick_targets(dr_sets, n, seed):
    test = np.asarray(dr_sets["sets"]["test_id"])
    idx = np.sort(np.random.default_rng(seed).choice(len(test), n, replace=False))
    return [(int(i), {k: float(v) for k, v in zip(dr_sets["params"], test[i])}) for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="pretrained train_jg0_dr run dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default="best_policy")
    ap.add_argument("--targets", type=int, default=4, help="number of held-out test_id sets used as targets")
    ap.add_argument("--target-seed", type=int, default=20261130)
    ap.add_argument("--updates", type=int, nargs="+", default=[500, 2000, 8000])
    ap.add_argument("--budget", type=int, default=20_000, help="target-sim transitions, pre-roll included")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--launches", type=int, default=20)
    ap.add_argument("--env-workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import sys

    sys.path.insert(0, str(REPO))
    import flax
    import jax
    import jax.numpy as jnp

    from scripts.goal_conditioned_rl import jg0_ctx
    from scripts.goal_conditioned_rl.context_encoder import ContextModel
    from scripts.goal_conditioned_rl.crl_env import load_sim_config, make_env, policy_state
    from scripts.goal_conditioned_rl.dr_params import PARAMS
    from scripts.goal_conditioned_rl.train_jg0 import lattice_goals
    from scripts.goal_conditioned_rl.train_jg0_dr import (ACTION_DIM, FRAME_DIM, GOAL_DIM, OBS_STATE_DIM, RADIUS,
                                                          EnvPool, newest_frame)

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    dr_sets = json.loads((run / "dr_sets.json").read_text())
    ctx_cfg = cfg.get("context", {}) or {}
    source = ctx_cfg.get("source", "none")
    T = int(cfg["preroll_steps"])
    gamma, B, chunk_len = float(cfg["gamma"]), int(cfg["batch_size"]), int(cfg["update_chunk"])
    assert all(u % (a.chunks * chunk_len) == 0 for u in a.updates), "updates must split into chunks of update_chunk"
    log = open(out / "adapt.log", "a")

    def emit(d):
        line = json.dumps(d)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    sim = load_sim_config()["simulator_params"]
    sim.update(cfg.get("sim_overrides") or {})
    centre = np.array([float(sim[k]) for k in PARAMS])
    scale = float((cfg.get("dr") or {}).get("scale", 0.25))
    rel = lambda d: ((np.array([d[k] for k in PARAMS]) / centre) - 1) / scale  # = DRSpace.rel (oracle context)

    # ------------------------------------------------------------------------------------- policy + encoder
    def load_policy():
        lr = jg0_ctx.CtxLearner.load(run / f"{a.checkpoint}.msgpack")
        return jax.device_put(lr, jax.devices()[0])

    cm, enc_state = None, None
    if source == "encoder":
        cm = ContextModel(dict(ctx_cfg.get("encoder", {}) or {}, context_len=T))
        tmpl = cm.init(0)
        st = flax.serialization.msgpack_restore((run / f"{a.checkpoint}_encoder.msgpack").read_bytes())
        enc_state = jax.device_put(flax.serialization.from_state_dict(jax.device_get(tmpl), st))
    learner0 = load_policy()
    ctx_dim = int(learner0.config["ctx_dim"])

    def h_of(pre_s, pre_a, pre_sn, params_list):
        """[N, ctx] context for N pre-rolls (encoder: mu of the frozen encoder) or parameter dicts (oracle)."""
        if source == "encoder":
            outs = []
            for i in range(0, len(pre_s), 4096):
                mu, _ = cm.mu_logstd(enc_state, jnp.asarray(pre_s[i:i + 4096]), jnp.asarray(pre_a[i:i + 4096]),
                                     jnp.asarray(pre_sn[i:i + 4096]))
                outs.append(np.asarray(mu))
            return np.concatenate(outs).astype(np.float32)
        if source == "oracle":
            return np.stack([rel(p) for p in params_list]).astype(np.float32)
        return np.zeros((len(pre_s), 0), np.float32)

    # ------------------------------------------------------------------------------------------- goals / eval
    lattice = lattice_goals(int(cfg.get("lattice_rows", 5)), int(cfg.get("lattice_cols", 7)))
    left, right = left_right(lattice)
    eval_goals = np.concatenate([left, right])
    eval_h = int(cfg.get("eval_horizon", 600))
    pool = EnvPool(a.env_workers, a.lanes, a.seed, cfg.get("sim_overrides"), int(cfg.get("action_latency", 0)),
                   int(cfg.get("max_timesteps", 7000)), T)

    def evaluate(learner, params, tag):
        items = []
        for l in range(a.launches):
            pre_seed = 570_000 + l  # paired across before / after: same pre-roll and launch per (goal, launch)
            for gi in eval_goals:
                items.append((lattice[gi], 900_000 + l, params, pre_seed))
        act = lambda o, g: np.asarray(learner.sample_actions(jnp.asarray(o), jnp.asarray(g)))
        t0 = time.time()
        res = pool.evaluate(lambda pre: h_of(pre["s"], pre["a"], pre["sn"], [it[2] for it in items]), act, items,
                            eval_h, 1)
        gidx = np.tile(eval_goals, a.launches)
        hit = res["min_d"] < RADIUS
        r = dict(tag=tag, seconds=round(time.time() - t0, 1))
        for side, ids in (("left", left), ("right", right)):
            m = np.isin(gidx, ids)
            r.update({f"{side}_hit10": float(hit[m].mean()), f"{side}_stop": float(res["stop"][m].mean()),
                      f"{side}_dropped": float(res["dropped"][m].mean()),
                      f"{side}_min_dist": float(res["min_d"][m].mean())})
        r["per_goal_hit10"] = {int(g): float(hit[gidx == g].mean()) for g in eval_goals}
        return r

    # --------------------------------------------------------------------------------------------- adaptation
    def preroll(params, seed):
        """One T-step reward-free random pre-roll in the target sim (as the trainer's eval pre-roll)."""
        from airhockey.airhockey_base import get_box2d_simulator_fn

        scfg = load_sim_config(max_timesteps=int(cfg.get("max_timesteps", 7000)))
        for k, v in (cfg.get("sim_overrides") or {}).items():
            scfg["simulator_params"][k] = v
        e = make_env(scfg, seed, int(cfg.get("action_latency", 0)))
        for k, v in params.items():
            setattr(e.simulator_params, k, float(v))
        e.simulator = get_box2d_simulator_fn().from_dict(vars(e.simulator_params))
        prng = np.random.default_rng(seed)
        S = np.zeros((T, OBS_STATE_DIM), np.float32)
        A = np.zeros((T, ACTION_DIM), np.float32)
        SN = np.zeros((T, FRAME_DIM), np.float32)
        o, _ = e.reset(seed=seed)
        la = np.zeros(ACTION_DIM, np.float32)
        for t in range(T):
            act = prng.uniform(-1, 1, ACTION_DIM).astype(np.float32)
            S[t], A[t] = policy_state(o, la), act
            o, _, term, trunc, _ = e.step(act)
            SN[t] = newest_frame(o)
            la = act
            if term or trunc:
                o, _ = e.reset(seed=int(prng.integers(2**31)))
                la = np.zeros(ACTION_DIM, np.float32)
        e.close()
        return S, A, SN

    N = a.budget

    @jax.jit
    def insert(rep, slots, s, a_, g, r):
        return dict(observations=rep["observations"].at[slots].set(s), actions=rep["actions"].at[slots].set(a_),
                    next_goal_observations=rep["next_goal_observations"].at[slots].set(g),
                    remaining=rep["remaining"].at[slots].set(r))

    def sample(rep, h, key, size):  # = train_jg0_dr.sample (= jg0.sample_replay) with one context row for all
        key, rows_key, future_key = jax.random.split(key, 3)
        rows = jax.random.randint(rows_key, (B,), 0, size)
        remaining = rep['remaining'][rows]
        u = jax.random.uniform(future_key, (B,), minval=1e-8, maxval=1.)
        log_d = jnp.log(jnp.asarray(max(gamma, 1e-8), jnp.float32))
        offset = jnp.floor(jnp.log1p(u * jnp.expm1(remaining * log_d)) / log_d)
        offset = jnp.clip(offset.astype(jnp.int32), 0, remaining - 1)
        slots = (rows + offset) % rep['observations'].shape[0]
        goals = rep['next_goal_observations'][slots]
        obs = jnp.concatenate([rep['observations'][rows], jnp.broadcast_to(h, (B, h.shape[0]))], -1)
        return key, dict(observations=obs, actions=rep['actions'][rows], value_goals=goals, actor_goals=goals)

    @jax.jit
    def train_chunk(learner, rep, h, key, size):
        def body(c, _):
            learner, key = c
            key, batch = sample(rep, h, key, size)
            learner, info = learner.update(batch)
            return (learner, key), info
        (learner, key), info = jax.lax.scan(body, (learner, key), None, length=chunk_len)
        return learner, key, jax.tree_util.tree_map(jnp.mean, info)

    # jg0's lane rule: ids spread over the pretraining's 500 collection lanes (voted head + per-head lanes)
    lane_ids = jnp.asarray(np.linspace(0, int(learner0.config["ensemble_collection_lanes"]) - 1, a.lanes).astype(int),
                           jnp.int32)
    pool.set_goal_pool(lattice[left])
    crl_budget = a.budget - T  # every step records one transition per lane: lanes x steps = budget exactly
    assert crl_budget % a.lanes == 0, (crl_budget, a.lanes)
    total_steps = crl_budget // a.lanes
    steps_per_chunk = [total_steps // a.chunks + (c < total_steps % a.chunks) for c in range(a.chunks)]

    targets = pick_targets(dr_sets, a.targets, a.target_seed)
    emit(dict(start=True, run=str(run), checkpoint=a.checkpoint, source=source, ctx_dim=ctx_dim,
              condition=ctx_cfg.get("condition"), targets=[t[0] for t in targets], updates=a.updates,
              budget=a.budget, preroll=T, chunks=a.chunks, lanes=a.lanes, launches=a.launches,
              left_goals=left.tolist(), right_goals=right.tolist()))
    results = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    for ti, params in targets:
        tk = f"test{ti:02d}"
        R = results.setdefault(tk, dict(params=params, runs={}))
        if "before" not in R:
            R["before"] = evaluate(learner0, params, "before")
            emit(dict(target=tk, **{k: v for k, v in R["before"].items() if k != "per_goal_hit10"}))
        S0, A0, SN0 = preroll(params, 31_000 + ti)
        h = h_of(S0[None], A0[None], SN0[None], [params])[0]
        for U in a.updates:
            if str(U) in R["runs"]:
                continue
            learner = load_policy()
            rep = dict(observations=jnp.zeros((N, OBS_STATE_DIM), jnp.float32),
                       actions=jnp.zeros((N, ACTION_DIM), jnp.float32),
                       next_goal_observations=jnp.zeros((N, GOAL_DIM), jnp.float32),
                       remaining=jnp.ones((N,), jnp.int32))
            written, used = 0, T
            key = jax.random.PRNGKey(a.seed * 1000 + ti * 10 + 7)
            ckey = jax.random.PRNGKey(a.seed * 1000 + ti * 10 + 8)
            hj = jnp.asarray(h)
            curve = []
            for c in range(a.chunks):
                t0 = time.time()
                states, goals = pool.start_round([params] * a.lanes)
                for t in range(steps_per_chunk[c]):
                    key, sub = jax.random.split(key)
                    obs = np.concatenate([states, np.broadcast_to(h, (a.lanes, ctx_dim))], -1).astype(np.float32)
                    actions = np.asarray(learner.sample_actions(jnp.asarray(obs), jnp.asarray(goals), sub, 1.0,
                                                                lane_ids))
                    states, goals, _ = pool.step(actions, record=True)
                (s, a_, g, rem, lane), stats = pool.finish_round()
                assert len(s) == a.lanes * steps_per_chunk[c], (len(s), steps_per_chunk[c])
                slots = jnp.asarray(written + np.arange(len(s)))
                rep = insert(rep, slots, jnp.asarray(s), jnp.asarray(a_), jnp.asarray(g), jnp.asarray(rem))
                written += len(s)
                used += len(s)
                t_col = time.time() - t0
                infos = []
                for _ in range(U // a.chunks // chunk_len):
                    learner, ckey, info = train_chunk(learner, rep, hj, ckey, jnp.int32(written))
                    infos.append(info)
                infos = jax.device_get(infos)
                info = {k: float(np.mean([i[k] for i in infos])) for k in infos[0]} if infos else {}
                ev = evaluate(learner, params, f"U{U}_chunk{c + 1}")
                lens = np.array([x[0] for x in stats])
                rec = dict(target=tk, updates=U, chunk=c + 1, transitions=used, updates_done=U // a.chunks * (c + 1),
                           episodes=len(stats), ep_len=float(lens.mean()) if len(lens) else 0.0,
                           collect_hit10=float(np.mean([x[1] < RADIUS for x in stats])) if stats else 0.0,
                           t_collect=round(t_col, 1), **{k: round(v, 5) for k, v in info.items()},
                           **{k: v for k, v in ev.items() if k not in ("per_goal_hit10", "tag")})
                emit(rec)
                curve.append(dict(rec, per_goal_hit10=ev["per_goal_hit10"]))
            assert used == a.budget, (used, a.budget)
            R["runs"][str(U)] = curve
            (out / "results.json").write_text(json.dumps(results))
        (out / "results.json").write_text(json.dumps(results))
    emit(dict(all_done=True))
    pool.close()


if __name__ == "__main__":
    main()
