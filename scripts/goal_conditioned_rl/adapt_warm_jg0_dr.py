"""Spec 11.2 with a warm replay: the box-A DR CRL policies, a frozen-policy box-A replay fill, then 20k transitions
of continued training under four data conditions, evaluated on the left (adapted) and right (held-out) goals.

Follows adapt_jg0_dr.py (fresh target-only replay, kept unchanged and reproducible). Per (arm, seed) process:

  1. Warm-up fill (no gradient updates): the pretrained policy (+ its encoder, frozen) collects exactly as in
     pretraining (train_jg0_dr.py): ``lanes`` = 500 lanes x ``round_steps`` = 1000 steps per round, one box-A
     parameter set per lane per round (training sampler: held-out neighbourhoods rejected), a 100-step random
     pre-roll per lane per round (the encoder's context; not CRL rows), goals uniform over the upper half, jg0's
     lane rule. ceil(replay_size / CRL rows per round) = 3 rounds, i.e. the 1M FIFO replay and the 1500
     encoder instances are full, as at the end of pretraining.
  2. Before: evaluate on each target (left 15 / right 15 lattice goals, ``launches`` launches, paired seeds).
  3. Conditions, each from the checkpoint (weights + Adam state, encoder weights + Adam state) and the filled
     buffers, U gradient updates over a budget of 20k env steps (pre-rolls included), ``lanes`` = 10 lanes x 2000
     steps in ``chunks`` = 4 chunks of 500 steps; U / chunks updates after each chunk, then an eval:
       mix            target sim, left goals; CRL batches (and encoder batches) half from the warm replay, half
                      from a separate target replay
       append_target  target sim, left goals; rows appended to the warm FIFO replay, uniform sampling (pretraining)
       append_dr      box-A DR (new parameter set per lane every 1000 steps, each with its pre-roll), uniform
                      goals, appended to the warm FIFO; target-independent, so trained once and evaluated on
                      every target
       fresh          target sim, left goals; a fresh target-only replay (adapt_jg0_dr.py's recipe, with the
                      per-lane pre-rolls below)
     Target-sim conditions: one 100-step random pre-roll per lane at the start (10 pre-rolls, 1000 steps of the
     budget, 19,000 CRL rows); each lane's h is inferred from its own pre-roll. Encoder arms: ``--encoder train``
     continues the encoder's own training interleaved with CRL as in pretraining (same ratio, same per-chunk
     h-table recompute; acting h recomputed each chunk); ``--encoder frozen`` keeps the checkpoint's encoder.

    .venv/bin/python -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run runs/crl/jg0_drfeas/ctx_critic_s0 \
        --out runs/crl/adapt_11_2_warm/ctx_critic_s0 [--encoder frozen] [--conditions mix fresh] [--updates 2000]
    Specialist ceiling (no fill / adaptation):  --run runs/crl/specialists/target0_s0 --targets target0 --eval-only

Sim2sim adaptation (plan 2026-12-09_06-51, section 5; --s2s-setting): targets from configs/crl/sim2sim/targets.json
in the setting's own sim (s2: noisy sim, action latency 2), from the final checkpoint and its saved warm buffer
(--load-replay; padded to the larger budget), append_target, evaluations only at --eval-at target steps (target LEFT /
RIGHT goals, plus --source-eval: pretraining's val_id on the clean sim, all 35 goals), and per --milestones window the
latest checkpoint at the milestone and the best one on LEFT hit10 among the window's evaluations:

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run runs/crl/s2s/pretrain/baseline_s0 \
        --out runs/crl/s2s/adapt/s2/baseline_s0_s2_0 --checkpoint final_policy \
        --load-replay runs/crl/s2s/warm/baseline_s0/warm_replay.npz --s2s-setting s2 --targets s2_0 \
        --conditions append_target --budget 200000 --updates 20000 --chunks 40 \
        --eval-at 5000 10000 20000 30000 50000 75000 100000 150000 200000 --milestones 20000 200000 --source-eval
"""

from __future__ import annotations

import argparse
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
CONDITIONS = ("mix", "append_target", "append_dr", "fresh")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="pretrained train_jg0_dr run dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", default="best_policy")
    ap.add_argument("--targets", nargs="+", default=["target0", "target1", "target2", "target3"])
    ap.add_argument("--targets-file", default="runs/crl/dr_feasibility/specialists.json")
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--encoder", default="train", choices=["train", "frozen"])
    ap.add_argument("--updates", type=int, default=2000)
    ap.add_argument("--budget", type=int, default=20_000, help="env steps per condition, pre-rolls included")
    ap.add_argument("--chunks", type=int, default=4)
    ap.add_argument("--lanes", type=int, default=10)
    ap.add_argument("--mix-frac", type=float, default=0.5, help="share of each batch from the target replay (mix)")
    ap.add_argument("--fill-rounds", type=int, default=0, help="0 = enough rounds to fill the replay")
    ap.add_argument("--fill-lanes", type=int, default=0, help="0 = the pretraining lanes")
    ap.add_argument("--launches", type=int, default=20)
    ap.add_argument("--env-workers", type=int, default=6)
    ap.add_argument("--fill-workers", type=int, default=12)
    ap.add_argument("--eval-only", action="store_true", help="only the before eval (e.g. the specialists)")
    ap.add_argument("--save-replay", action="store_true",
                    help="save the warm-up fill (CRL replay + encoder instances) to <out>/warm_replay.npz")
    ap.add_argument("--fill-only", action="store_true",
                    help="only the frozen-policy fill (saved with --save-replay) and the pretraining-eval sanity "
                         "check of --checkpoint (val_id + test_id); no targets, no adaptation (sim2sim round 1)")
    ap.add_argument("--load-replay", default=None,
                    help="warm_replay.npz from an earlier --save-replay run: skip the fill and start from it")
    ap.add_argument("--pretrain-eval", action="store_true",
                    help="also evaluate with pretraining's own eval (train_jg0_dr: val_id 1 launch, test_id "
                         "--pretrain-launches launches, full 5x7 lattice, same seeds) before adapting and during / "
                         "after append_dr (the buffer sanity check)")
    ap.add_argument("--pretrain-launches", type=int, default=2, help="test_id launches (pretraining final eval: 2)")
    ap.add_argument("--all-targets", action="store_true", help="use every target in --targets-file (ignores --targets)")
    ap.add_argument("--matched-control", action="store_true",
                    help="many-target mode: per target, the adapted conditions and a no-target control (append_dr) "
                         "with its own seed, run back to back; each evaluated on that target only")
    ap.add_argument("--final-eval-only", action="store_true", help="evaluate only after the last chunk (and before)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--residual-scale", type=float, default=0.0,
                    help="spec 11.3: > 0 freezes the base actor and trains a zero-init residual actor (residual_ctx.py)")
    ap.add_argument("--critic", default="existing", choices=["existing", "fresh"],
                    help="keep training the pretrained critic, or re-initialise it (TD3-style); with --residual-scale "
                         "0 'fresh' re-initialises the critic and keeps training the full pretrained actor")
    ap.add_argument("--check-residual-init", action="store_true",
                    help="with --residual-scale: also evaluate the untrained residual policy (must equal 'before')")
    ap.add_argument("--s2s-setting", default=None, choices=["s1_id", "s1_ood", "s2"],
                    help="sim2sim: targets (--targets names) and their sim from --s2s-targets")
    ap.add_argument("--s2s-targets", default="configs/crl/sim2sim/targets.json")
    ap.add_argument("--eval-at", type=int, nargs="*", default=[],
                    help="evaluate only after these target steps (default: every chunk)")
    ap.add_argument("--milestones", type=int, nargs="*", default=[],
                    help="save <target>_latest_<m>k at each milestone and <target>_best_<lo>k-<hi>k (best LEFT hit10 "
                         "among the window's evaluations); milestones must be in --eval-at")
    ap.add_argument("--source-eval", action="store_true",
                    help="at every evaluation also run pretraining's val_id eval (clean sim, all goals): forgetting")
    ap.add_argument("--lr-actor", type=float, default=None,
                    help="adaptation lr of the actor and the entropy temperature (default: the checkpoint's, 3e-4)")
    ap.add_argument("--lr-critic", type=float, default=None,
                    help="adaptation lr of the critic (sa_encoder + g_encoder; default: the checkpoint's, 3e-4)")
    ap.add_argument("--lr-alpha", type=float, default=None,
                    help="adaptation lr of the entropy temperature (default: --lr-actor if given, else the checkpoint's)")
    a = ap.parse_args()

    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import sys

    sys.path.insert(0, str(REPO))
    import flax
    import jax
    import jax.numpy as jnp

    from scripts.goal_conditioned_rl import jg0_ctx
    from scripts.goal_conditioned_rl.adapt_jg0_dr import left_right
    from scripts.goal_conditioned_rl.context_encoder import ContextModel
    from scripts.goal_conditioned_rl.crl_env import load_sim_config
    from scripts.goal_conditioned_rl.dr_params import PARAMS, DRSpace
    from scripts.goal_conditioned_rl.residual_ctx import CRITIC_KEYS, _replace_keys, make_residual

    def fresh_critic(lrn, seed):
        """Pretrained actor / alpha, re-initialised critic encoders, fresh Adam state (11.3a's critic reset)."""
        import optax
        c = lrn.config
        fs = int(np.random.SeedSequence([seed, 7717]).generate_state(1)[0])
        fresh = jax.device_put(jg0_ctx.build(fs, dict(c)).heads.params, jax.devices()[0])
        params = _replace_keys(lrn.heads.params, fresh, CRITIC_KEYS)
        opt_state = jax.vmap(optax.adam(c["lr"]).init)(params)
        return lrn.replace(heads=lrn.heads.replace(params=params, opt_state=opt_state))
    from scripts.goal_conditioned_rl.train_jg0 import lattice_goals
    from scripts.goal_conditioned_rl.train_jg0_dr import (ACTION_DIM, FRAME_DIM, GOAL_DIM, OBS_STATE_DIM, RADIUS,
                                                          EnvPool)

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    ctx_cfg = cfg.get("context", {}) or {}
    source = ctx_cfg.get("source", "none")
    T, R = int(cfg["preroll_steps"]), int(cfg["round_steps"])
    gamma, B, chunk_len = float(cfg["gamma"]), int(cfg["batch_size"]), int(cfg["update_chunk"])
    upr, NW = int(cfg["updates_per_round"]), int(cfg["replay_size"])
    U, C, L = a.updates, a.chunks, a.lanes
    assert U % (C * chunk_len) == 0, "updates must split into chunks of update_chunk"
    assert a.budget % (L * C) == 0
    lane_steps = a.budget // L                 # 2000
    cstep = lane_steps // C                    # 500 env steps per lane per chunk
    assert R % cstep == 0 and cstep > T, (R, cstep)
    log = open(out / "adapt.log", "a")

    def emit(d):
        line = json.dumps(d)
        print(line, flush=True)
        log.write(line + "\n")
        log.flush()

    sim = load_sim_config()["simulator_params"]
    sim.update(cfg.get("sim_overrides") or {})
    dr_cfg = cfg.get("dr", {}) or {}
    holdout = None
    if cfg.get("sim2sim_targets"):  # sim2sim pretraining: the s1_id / s2 targets were held out of training too
        s2s = json.loads((REPO / cfg["sim2sim_targets"]).read_text())
        holdout = np.array([[float(t[k]) for k in PARAMS] for sn in ("s1_id", "s2")
                            for t in s2s["settings"][sn]["targets"].values()])
    space = DRSpace(sim, scale=float(dr_cfg.get("scale", 0.25)),
                    excluded_fraction=float(dr_cfg.get("excluded_fraction", 0.15)), ranges=dr_cfg.get("ranges") or None,
                    extra_holdout=holdout)
    dr_sets = json.loads((run / "dr_sets.json").read_text())
    assert abs(space.r_excl - float(dr_sets["r_excl"])) < 1e-9, "DR exclusion radius differs from pretraining"
    assert np.allclose(space.from_u(space.test_u), np.asarray(dr_sets["sets"]["test_id"]), rtol=1e-5), \
        "DR space differs from pretraining"
    rel = lambda d: space.rel(np.array([d[k] for k in PARAMS])).astype(np.float32)
    t_over, t_lat = cfg.get("sim_overrides"), int(cfg.get("action_latency", 0))  # the sim targets run in
    if a.s2s_setting:
        s2s_all = json.loads((REPO / a.s2s_targets).read_text())
        st = s2s_all["settings"][a.s2s_setting]
        tsim = s2s_all["sims"][st["sim"]]  # as train_jg0_dr's s2 eval pool and the specialists
        t_over, t_lat = dict(tsim["sim_overrides"]), int(tsim["action_latency"])
        targets = [(n, {k: float(st["targets"][n][k]) for k in PARAMS}) for n in a.targets]
    else:
        spec = json.loads(Path(a.targets_file).read_text())
        names = [] if a.fill_only else (sorted(spec) if a.all_targets else a.targets)
        targets = [(name, {k: float(spec[name]["params"][k]) for k in PARAMS}) for name in names]
    eval_at = sorted(set(a.eval_at))
    assert set(a.milestones) <= set(eval_at) or not eval_at, "milestones must be evaluated"

    # ------------------------------------------------------------------------------------- policy + encoder
    def load_policy():
        lrn = jg0_ctx.CtxLearner.load(run / f"{a.checkpoint}.msgpack")
        if a.lr_actor is not None or a.lr_critic is not None or a.lr_alpha is not None:  # per-module lr: a scale
            base, fa, fc = float(lrn.config["lr"]), a.lr_actor, a.lr_critic           # on the Adam update
            fl = a.lr_alpha if a.lr_alpha is not None else fa
            sc = tuple((k, (f if f is not None else base) / base) for ks, f in
                       ((("modules_actor",), fa), (("modules_alpha",), fl),
                        (("modules_sa_encoder", "modules_g_encoder"), fc)) for k in ks)
            lrn = lrn.replace(heads=lrn.heads.replace(config=flax.core.FrozenDict({**lrn.config, "lr_scale": sc})))
        return jax.device_put(lrn, jax.devices()[0])

    learner0 = load_policy()
    ctx_dim = int(learner0.config["ctx_dim"])
    cm, enc0 = None, None
    if source == "encoder":
        cm = ContextModel(dict(ctx_cfg.get("encoder", {}) or {}, context_len=T))
        st = flax.serialization.msgpack_restore((run / f"{a.checkpoint}_encoder.msgpack").read_bytes())
        enc0 = jax.device_put(flax.serialization.from_state_dict(jax.device_get(cm.init(0)), st))
    enc_train = cm is not None and a.encoder == "train"
    n_scan = U // C // chunk_len               # CRL scans of chunk_len updates per env chunk
    enc_per_scan = int(cm.c["updates_per_round"]) // (upr // chunk_len) if cm is not None else 0
    min_len = T + 2 * int(cm.c["query_gap"]) + 1 if cm is not None else 0

    def h_of(enc, pre_s, pre_a, pre_sn, params_list):
        if source == "encoder":
            outs = []
            for i in range(0, len(pre_s), 4096):
                mu, _ = cm.mu_logstd(enc, jnp.asarray(pre_s[i:i + 4096]), jnp.asarray(pre_a[i:i + 4096]),
                                     jnp.asarray(pre_sn[i:i + 4096]))
                outs.append(np.asarray(mu))
            return np.concatenate(outs).astype(np.float32)
        if source == "oracle":
            return np.stack([rel(p) for p in params_list])
        return np.zeros((len(pre_s), 0), np.float32)

    # ------------------------------------------------------------------------------------------------- eval
    lattice = lattice_goals(int(cfg.get("lattice_rows", 5)), int(cfg.get("lattice_cols", 7)))
    left, right = left_right(lattice)
    eval_goals = np.concatenate([left, right])
    eval_h = int(cfg.get("eval_horizon", 600))
    pool = None

    def evaluate(learner, enc, params, tag):
        items = []
        for l in range(a.launches):
            pre_seed = 570_000 + l  # paired across all evals (same as adapt_jg0_dr.py)
            for gi in eval_goals:
                items.append((lattice[gi], 900_000 + l, params, pre_seed))
        act = lambda o, g: np.asarray(learner.sample_actions(jnp.asarray(o), jnp.asarray(g)))
        t0 = time.time()
        res = pool.evaluate(lambda pre: h_of(enc, pre["s"], pre["a"], pre["sn"], [it[2] for it in items]), act,
                            items, eval_h, 1)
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

    group_seed = dict(val_id=1, test_id=2)  # = train_jg0_dr.run_eval's seeds (pre-roll and launch per set / launch)

    def pretrain_eval(learner, enc, tag, groups=("val_id", "test_id"), pool_=None):
        """train_jg0_dr's eval on its own held-out sets: every lattice goal, val_id 1 launch (the training-time eval
        that picked the best checkpoint), test_id a.pretrain_launches launches (the final eval). Same items/seeds."""
        r = dict(tag=tag)
        for gname in groups:
            vals = np.asarray(dr_sets["sets"][gname])
            launches = 1 if gname == "val_id" else a.pretrain_launches
            items, set_idx = [], []
            for si, v in enumerate(vals):
                pd = space.as_dicts(v)[0]
                for l in range(launches):
                    pre_seed = 500_000 + 10_000 * group_seed[gname] + 10 * si + l
                    for g in lattice:
                        items.append((g, 900_000 + l, pd, pre_seed))
                        set_idx.append(si)
            act = lambda o, g: np.asarray(learner.sample_actions(jnp.asarray(o), jnp.asarray(g)))
            t0 = time.time()
            res = (pool_ or pool).evaluate(lambda pre: h_of(enc, pre["s"], pre["a"], pre["sn"],
                                                            [it[2] for it in items]), act, items, eval_h, 1)
            hit = res["min_d"] < RADIUS
            set_idx = np.array(set_idx)
            r[gname] = dict(hit10=float(hit.mean()), hit5=float(np.mean(res["min_d"] < 0.05)),
                            stop=float(res["stop"].mean()), dropped=float(res["dropped"].mean()),
                            min_dist=float(res["min_d"].mean()), n=int(len(items)),
                            hit10_per_set=[float(hit[set_idx == si].mean()) for si in range(len(vals))],
                            seconds=round(time.time() - t0, 1))
        return r

    results = json.loads((out / "results.json").read_text()) if (out / "results.json").exists() else {}
    save = lambda: (out / "results.json").write_text(json.dumps(results))

    pre_path = out / "pretrain_eval.json"  # buffer sanity check: fill stats + pretraining-eval results by tag
    pre_res = json.loads(pre_path.read_text()) if pre_path.exists() else {}

    def record_pre(r):
        pre_res[r["tag"]] = r
        pre_path.write_text(json.dumps(pre_res))
        emit(dict(pretrain_eval=r["tag"], **{f"{g}_{k}": v for g in ("val_id", "test_id") if g in r
                                             for k, v in r[g].items() if k != "hit10_per_set"}))
    emit(dict(start=True, run=str(run), source=source, ctx_dim=ctx_dim, encoder=a.encoder if cm else None,
              targets=a.targets, conditions=a.conditions, updates=U, budget=a.budget, chunks=C, lanes=L,
              mix_frac=a.mix_frac, enc_per_scan=enc_per_scan if enc_train else 0, eval_only=a.eval_only,
              residual_scale=a.residual_scale, critic=a.critic,
              lr=float(learner0.config["lr"]), lr_scale=learner0.config.get("lr_scale")))

    if a.eval_only:
        pool = EnvPool(a.env_workers, L, a.seed, t_over, t_lat, int(cfg.get("max_timesteps", 7000)), T)
        for name, params in targets:
            if "before" not in results.setdefault(name, dict(params=params, runs={})):
                results[name]["before"] = evaluate(learner0, enc0, params, "before")
                emit(dict(target=name, **{k: v for k, v in results[name]["before"].items() if k != "per_goal_hit10"}))
                save()
        emit(dict(all_done=True))
        pool.close()
        return

    todo = [c for c in a.conditions if not all(c in results.get(n, {}).get("runs", {}) for n, _ in targets)]
    if not todo and not a.fill_only:
        emit(dict(all_done=True))
        return

    # ------------------------------------------------------------------------------------------- buffers
    FL = a.fill_lanes or int(cfg["lanes"])
    rows_round = FL * (R - T)
    n_fill = a.fill_rounds or -(-NW // rows_round)
    IW = n_fill * FL                                # warm instances (= pretraining's instance slots)
    NT = a.budget
    n_new_max = L * (lane_steps // R if lane_steps % R == 0 else lane_steps // R + 1)
    IT = IW + n_new_max
    rep = dict(observations=jnp.zeros((NW + NT, OBS_STATE_DIM), jnp.float32),
               actions=jnp.zeros((NW + NT, ACTION_DIM), jnp.float32),
               next_goal_observations=jnp.zeros((NW + NT, GOAL_DIM), jnp.float32),
               remaining=jnp.ones((NW + NT,), jnp.int32), inst=jnp.zeros((NW + NT,), jnp.int32))
    eb = dict(s=jnp.zeros((IT, R, OBS_STATE_DIM), jnp.float32), a=jnp.zeros((IT, R, ACTION_DIM), jnp.float32),
              sn=jnp.zeros((IT, R, FRAME_DIM), jnp.float32)) if cm is not None else None
    ilen = np.zeros(IT, np.int32)
    otab = np.zeros((IT, space.dim if source == "oracle" else 0), np.float32)

    @jax.jit
    def insert(rep, slots, s, a_, g, r, ins):
        return dict(observations=rep["observations"].at[slots].set(s), actions=rep["actions"].at[slots].set(a_),
                    next_goal_observations=rep["next_goal_observations"].at[slots].set(g),
                    remaining=rep["remaining"].at[slots].set(r), inst=rep["inst"].at[slots].set(ins))

    def put_inst(eb, inst_ids, off, S, A, SN):  # S: [steps, lanes, ...] -> rows [off, off + steps) of each instance
        n = S.shape[0]
        ids = jnp.asarray(inst_ids)
        return {k: eb[k].at[ids, off:off + n].set(jnp.asarray(np.swapaxes(v, 0, 1)))
                for k, v in (("s", S), ("a", A), ("sn", SN))}

    # ------------------------------------------------------------------------------- 1. warm-up fill (frozen)
    replay_file = out / "warm_replay.npz"
    if a.load_replay:
        t_load = time.time()
        z = np.load(a.load_replay)
        meta = json.loads(str(z["meta"]))
        assert meta["run"] == str(run) and meta["checkpoint"] == a.checkpoint, (meta, str(run))
        zl = z["ilen"]
        assert z["rep_observations"].shape[0] >= NW and len(zl) >= IW and np.all(zl[:IW] == R) \
            and not np.any(zl[IW:]), "warm buffer layout differs (fill lanes / rounds)"
        if z["rep_observations"].shape[0] == NW + NT and len(zl) == IT:
            rep = {k: jnp.asarray(z[f"rep_{k}"]) for k in rep}
            if cm is not None:
                eb = {k: jnp.asarray(z[f"eb_{k}"]) for k in eb}
            ilen, otab = zl.copy(), z["otab"].copy()
        else:  # another budget: keep the warm part (FIFO rows [0, NW), instances [0, IW)), the rest stays empty
            rep = {k: v.at[:NW].set(jnp.asarray(z[f"rep_{k}"][:NW])) for k, v in rep.items()}
            if cm is not None:
                eb = {k: v.at[:IW].set(jnp.asarray(z[f"eb_{k}"][:IW])) for k, v in eb.items()}
            ilen[:IW] = zl[:IW]
            otab[:IW] = z["otab"][:IW]
        wW = int(meta["written"])
        fill_stats = meta["fill_stats"]
        emit(dict(replay_loaded=str(a.load_replay), written=wW, seconds=round(time.time() - t_load, 1)))
    else:
        fill_stats = []
        t_fill = time.time()
        fpool = EnvPool(a.fill_workers, FL, a.seed, cfg.get("sim_overrides"), int(cfg.get("action_latency", 0)),
                        int(cfg.get("max_timesteps", 7000)), T)
        rng_dr = np.random.default_rng([a.seed, 31, 5])
        key = jax.random.PRNGKey(a.seed * 7919 + 1)
        fill_ids = jnp.arange(FL, dtype=jnp.int32)
        wW = 0
        for rnd in range(n_fill):
            t0 = time.time()
            vals = space.sample_train(rng_dr, FL)
            lp = space.as_dicts(vals)
            states, goals = fpool.start_round(lp)
            S = np.zeros((R, FL, OBS_STATE_DIM), np.float32)
            A = np.zeros((R, FL, ACTION_DIM), np.float32)
            SN = np.zeros((R, FL, FRAME_DIM), np.float32)
            lane_h = np.zeros((FL, ctx_dim), np.float32)
            for t in range(R):
                if t == T:
                    fpool.begin_record()
                if t < T:
                    actions = rng_dr.uniform(-1, 1, (FL, ACTION_DIM)).astype(np.float32)
                else:
                    key, sub = jax.random.split(key)
                    actions = np.asarray(learner0.sample_actions(jnp.asarray(np.concatenate([states, lane_h], -1)),
                                                                 jnp.asarray(goals), sub, 1.0, fill_ids))
                S[t], A[t] = states, actions
                states, goals, SN[t] = fpool.step(actions, record=t >= T)
                if t == T - 1:
                    sw = lambda x: np.swapaxes(x[:T], 0, 1)
                    lane_h = h_of(enc0, sw(S), sw(A), sw(SN), lp)
            (s, a_, g, rem, lane), stats = fpool.finish_round()
            assert len(s) == rows_round, (len(s), rows_round)
            slot0 = rnd * FL
            rep = insert(rep, jnp.asarray((wW + np.arange(len(s))) % NW), jnp.asarray(s), jnp.asarray(a_),
                         jnp.asarray(g), jnp.asarray(rem), jnp.asarray(slot0 + lane))
            wW += len(s)
            ilen[slot0:slot0 + FL] = R
            if source == "oracle":
                otab[slot0:slot0 + FL] = space.rel(vals)
            if cm is not None:
                eb = put_inst(eb, slot0 + np.arange(FL), 0, S, A, SN)
            lens = np.array([x[0] for x in stats])
            fill_stats.append(dict(fill_round=rnd + 1, of=n_fill, rows=len(s), written=wW, episodes=len(stats),
                      ep_len=float(lens.mean()), drop_frac=float(np.mean([x[3] for x in stats])),
                      collect_hit10=float(np.mean([x[1] < RADIUS for x in stats])), seconds=round(time.time() - t0, 1)))
            emit(fill_stats[-1])
        fpool.close()
        emit(dict(fill_done=True, minutes=round((time.time() - t_fill) / 60, 1), replay_rows=min(wW, NW),
                  instances=IW))
        if a.save_replay:
            t_save = time.time()
            meta = dict(run=str(run), checkpoint=a.checkpoint, written=wW, fill_stats=fill_stats, seed=a.seed,
                        fill_lanes=FL, fill_rounds=n_fill, budget=NT)
            tmp = out / "warm_replay.tmp.npz"
            np.savez(tmp, meta=json.dumps(meta), ilen=ilen, otab=otab,
                     **{f"rep_{k}": np.asarray(v) for k, v in rep.items()},
                     **({f"eb_{k}": np.asarray(v) for k, v in eb.items()} if cm is not None else {}))
            tmp.replace(replay_file)
            emit(dict(replay_saved=str(replay_file), mb=round(replay_file.stat().st_size / 2**20),
                      seconds=round(time.time() - t_save, 1)))
    pre_res["fill_stats"] = fill_stats
    pre_path.write_text(json.dumps(pre_res))
    if a.fill_only:  # sanity check of the buffer's policy on pretraining's own held-out sets, then stop
        pool = EnvPool(a.env_workers, L, a.seed, cfg.get("sim_overrides"), int(cfg.get("action_latency", 0)),
                       int(cfg.get("max_timesteps", 7000)), T)
        if "before" not in pre_res:
            record_pre(pretrain_eval(learner0, enc0, "before"))
        emit(dict(all_done=True))
        pool.close()
        return
    base = (rep, eb, ilen.copy(), otab.copy(), wW)

    def residual_seed(cseed):  # residual / fresh-critic init: per run and condition seed
        return int(np.random.SeedSequence([zlib.crc32(str(run).encode()), int(cseed)]).generate_state(1)[0])

    # ------------------------------------------------------------------------------------- sampling / update
    def region(key, lo, size, mod, n, rep):
        """n rows uniform in [lo, lo + size) + jg0's geometric hindsight future offset inside the episode."""
        k1, k2 = jax.random.split(key)
        local = jax.random.randint(k1, (n,), 0, size)
        rows = lo + local
        remaining = rep["remaining"][rows]
        u = jax.random.uniform(k2, (n,), minval=1e-8, maxval=1.)
        log_d = jnp.log(jnp.asarray(max(gamma, 1e-8), jnp.float32))
        off = jnp.floor(jnp.log1p(u * jnp.expm1(remaining * log_d)) / log_d)
        off = jnp.clip(off.astype(jnp.int32), 0, remaining - 1)
        return rows, lo + (local + off) % mod

    def sample(rep, htab, key, spec_a, spec_b, nb):
        key, ka, kb = jax.random.split(key, 3)
        rows, slots = region(ka, *spec_a, B - nb, rep)
        if nb:
            rb, sb = region(kb, *spec_b, nb, rep)
            rows, slots = jnp.concatenate([rows, rb]), jnp.concatenate([slots, sb])
        goals = rep["next_goal_observations"][slots]
        obs = jnp.concatenate([rep["observations"][rows], htab[rep["inst"][rows]]], -1)
        return key, dict(observations=obs, actions=rep["actions"][rows], value_goals=goals, actor_goals=goals)

    def _train_chunk(learner, rep, htab, key, spec_a, spec_b, nb):
        def body(c, _):
            learner, key = c
            key, batch = sample(rep, htab, key, spec_a, spec_b, nb)
            learner, info = learner.update(batch)
            return (learner, key), info
        (learner, key), info = jax.lax.scan(body, (learner, key), None, length=chunk_len)
        return learner, key, jax.tree_util.tree_map(jnp.mean, info)

    train_chunk = jax.jit(_train_chunk, static_argnames=("nb",))
    i32 = lambda *x: tuple(jnp.int32(v) for v in x)
    lane_ids = jnp.asarray(np.linspace(0, int(learner0.config["ensemble_collection_lanes"]) - 1, L).astype(int),
                           jnp.int32)
    pool = EnvPool(a.env_workers, L, a.seed, t_over, t_lat, int(cfg.get("max_timesteps", 7000)), T)
    spool = (EnvPool(a.env_workers, L, a.seed + 100_003, cfg.get("sim_overrides"), int(cfg.get("action_latency", 0)),
                     int(cfg.get("max_timesteps", 7000)), T) if a.source_eval else None)  # pretraining's clean sim

    def save_ckpt(learner, enc, stem):
        learner.save(out / f"{stem}.msgpack")
        if cm is not None:
            (out / f"{stem}_encoder.msgpack").write_bytes(flax.serialization.msgpack_serialize(
                flax.serialization.to_state_dict(jax.device_get(enc))))

    def source_eval(learner, enc, tag):
        r = pretrain_eval(learner, enc, tag, ("val_id",), pool_=spool)["val_id"]
        return {f"source_{k}": v for k, v in r.items()}

    # ------------------------------------------------------------------------------------------- 2. before
    for name, params in targets:
        Rn = results.setdefault(name, dict(params=params, runs={}))
        if "before" not in Rn:
            Rn["before"] = evaluate(learner0, enc0, params, "before")
            if spool is not None:
                Rn["before"].update(source_eval(learner0, enc0, "before"))
            emit(dict(target=name, **{k: v for k, v in Rn["before"].items()
                                      if k not in ("per_goal_hit10", "source_hit10_per_set")}))
            save()
    if a.residual_scale > 0 and a.check_residual_init:
        for ti, (name, params) in enumerate(targets):
            if "residual_init" not in results[name]:
                lr0 = make_residual(load_policy(), a.residual_scale, a.critic, residual_seed(ti))
                results[name]["residual_init"] = evaluate(lr0, enc0, params, "residual_init")
                emit(dict(target=name, **{k: v for k, v in results[name]["residual_init"].items()
                                          if k != "per_goal_hit10"}))
                save()
    if a.pretrain_eval and "before" not in pre_res:
        record_pre(pretrain_eval(learner0, enc0, "before"))

    # ----------------------------------------------------------------------------------------- 3. conditions
    def run_condition(cond, tname, tparams, eval_targets, cseed):
        dr = cond == "append_dr"
        rep, eb, ilen, otab, wW = base
        ilen, otab = ilen.copy(), otab.copy()
        learner, enc = load_policy(), enc0
        if a.residual_scale > 0:
            learner = make_residual(learner, a.residual_scale, a.critic, residual_seed(cseed))
        elif a.critic == "fresh":  # no residual: re-initialised critic (phi / psi), pretrained actor keeps training;
            learner = fresh_critic(learner, residual_seed(cseed))  # fresh Adam state for the head, as 11.3a
        wT, used = 0, 0
        rng = np.random.default_rng([a.seed, 41, cseed])
        key = jax.random.PRNGKey(a.seed * 1000 + cseed * 10 + 7)
        ckey = jax.random.PRNGKey(a.seed * 1000 + cseed * 10 + 8)
        pool.set_goal_pool(None if dr else lattice[left])
        hsrc = np.zeros(L, np.int64)                 # instance holding each lane's current pre-roll
        lane_params = [tparams] * L
        curves = {n: [] for n, _ in eval_targets}
        win_best = {}  # milestone window -> best LEFT hit10 so far
        for c in range(C):
            t0 = time.time()
            off = (c * cstep) % R
            inst_ids = IW + (c * cstep // R) * L + np.arange(L)
            pre_now = (off == 0) if dr else (c == 0)
            if dr and off == 0:
                vals = space.sample_train(rng, L)
                lane_params = space.as_dicts(vals)
            if pre_now:
                hsrc = inst_ids.copy()
            states, goals = pool.start_round(lane_params)
            S = np.zeros((cstep, L, OBS_STATE_DIM), np.float32)
            A = np.zeros((cstep, L, ACTION_DIM), np.float32)
            SN = np.zeros((cstep, L, FRAME_DIM), np.float32)
            if not pre_now:  # acting h from each lane's pre-roll with the current encoder
                lane_h = h_of(enc, *(np.asarray(eb[k][jnp.asarray(hsrc), :T]) for k in ("s", "a", "sn")),
                              lane_params) if cm is not None else h_of(enc, np.zeros((L,)), None, None, lane_params)
            for t in range(cstep):
                if pre_now and t == T:
                    pool.begin_record()
                if pre_now and t < T:
                    actions = rng.uniform(-1, 1, (L, ACTION_DIM)).astype(np.float32)
                else:
                    key, sub = jax.random.split(key)
                    actions = np.asarray(learner.sample_actions(
                        jnp.asarray(np.concatenate([states, lane_h], -1).astype(np.float32)), jnp.asarray(goals), sub,
                        1.0, lane_ids))
                S[t], A[t] = states, actions
                states, goals, SN[t] = pool.step(actions, record=not (pre_now and t < T))
                if pre_now and t == T - 1:
                    sw = lambda x: np.swapaxes(x[:T], 0, 1)
                    lane_h = h_of(enc, sw(S), sw(A), sw(SN), lane_params)
            (s, a_, g, rem, lane), stats = pool.finish_round()
            n = len(s)
            assert n == L * (cstep - (T if pre_now else 0)), (n, cstep, pre_now)
            used += L * cstep
            if cond in ("mix", "fresh"):
                slots = NW + wT + np.arange(n)
                wT += n
            else:
                slots = (wW + np.arange(n)) % NW
                wW += n
            rep = insert(rep, jnp.asarray(slots), jnp.asarray(s), jnp.asarray(a_), jnp.asarray(g), jnp.asarray(rem),
                         jnp.asarray(hsrc[lane].astype(np.int32)))
            ilen[inst_ids] = off + cstep
            if source == "oracle":
                otab[inst_ids] = np.stack([rel(p) for p in lane_params])
            if cm is not None:
                eb = put_inst(eb, inst_ids, off, S, A, SN)
            t_col = time.time() - t0

            # updates: per scan of chunk_len CRL updates, the encoder's share first, then the h table (pretraining)
            new_valid = int(np.sum(ilen[IW:] >= min_len)) if cm is not None else 0
            if cond == "mix":
                spec_a, spec_b, nb = i32(0, min(wW, NW), NW), i32(NW, wT, NT), int(round(B * a.mix_frac))
                emix = (*i32(0, IW, IW, new_valid), jnp.float32(a.mix_frac))
            elif cond == "fresh":
                spec_a, spec_b, nb = i32(NW, wT, NT), i32(0, 1, 1), 0
                emix = (*i32(IW, new_valid, 0, 1), jnp.float32(0.0))
            else:
                spec_a, spec_b, nb = i32(0, min(wW, NW), NW), i32(0, 1, 1), 0
                emix = (*i32(0, IW + new_valid, 0, 1), jnp.float32(0.0))
            lens_j = jnp.asarray(ilen)
            t1 = time.time()
            infos, einfos = [], []
            for _ in range(n_scan):
                key, ke, kh = jax.random.split(key, 3)
                if enc_train and enc_per_scan > 0:
                    enc, ei = cm.train_scan(enc, eb, ke, jnp.int32(0), n_steps=enc_per_scan, lengths=lens_j, mix=emix)
                    einfos.append(ei)
                htab = cm.h_table(enc, eb, kh) if cm is not None else jnp.asarray(otab)
                learner, ckey, info = train_chunk(learner, rep, htab, ckey, spec_a, spec_b, nb=nb)
                infos.append(info)
            infos = jax.device_get(infos)
            info = {k: float(np.mean([i[k] for i in infos])) for k in infos[0]} if infos else {}
            if einfos:
                einfos = jax.device_get(einfos)
                info.update({k: float(np.mean([i[k] for i in einfos])) for k in einfos[0]})
            t_train = time.time() - t1
            lens = np.array([x[0] for x in stats])
            common = dict(condition=cond, chunk=c + 1, transitions=used, updates_done=U // C * (c + 1),
                          episodes=len(stats), ep_len=float(lens.mean()) if len(lens) else 0.0,
                          collect_hit10=float(np.mean([x[1] < RADIUS for x in stats])) if stats else 0.0,
                          target_rows=wT, enc_instances_new=new_valid, t_collect=round(t_col, 1),
                          t_train=round(t_train, 1), **{k: round(v, 5) for k, v in info.items()})
            do_eval = (used in eval_at) if eval_at else not (a.final_eval_only and c < C - 1)
            if not do_eval:
                emit(dict(target=eval_targets[0][0] if len(eval_targets) == 1 else None, **common))
                continue
            for en, ep in eval_targets:
                ev = evaluate(learner, enc, ep, f"{cond}_chunk{c + 1}")
                if spool is not None:
                    ev.update(source_eval(learner, enc, f"{cond}_chunk{c + 1}"))
                rec = dict(target=en, **common, **{k: v for k, v in ev.items()
                                                   if k not in ("per_goal_hit10", "tag", "source_hit10_per_set")})
                saved = []
                if a.milestones and len(eval_targets) == 1:
                    wi = next((i for i, m in enumerate(sorted(a.milestones)) if used <= m), None)
                    if wi is not None:
                        ms = sorted(a.milestones)
                        lo, hi = (0 if wi == 0 else ms[wi - 1]) // 1000, ms[wi] // 1000
                        if ev["left_hit10"] >= win_best.get(wi, -1.0):  # ties: the later one
                            win_best[wi] = ev["left_hit10"]
                            save_ckpt(learner, enc, f"{en}_best_{lo}k-{hi}k")
                            saved.append(f"best_{lo}k-{hi}k")
                        if used == ms[wi]:
                            save_ckpt(learner, enc, f"{en}_latest_{hi}k")
                            saved.append(f"latest_{hi}k")
                rec["saved"] = saved
                emit(rec)
                curves[en].append(dict(rec, per_goal_hit10=ev["per_goal_hit10"],
                                       source_hit10_per_set=ev.get("source_hit10_per_set")))
            if dr and a.pretrain_eval:  # buffer sanity check: pretraining's eval while training on the source sims
                last = c == C - 1
                record_pre(pretrain_eval(learner, enc, f"{cond}_chunk{c + 1}",
                                         ("val_id", "test_id") if last else ("val_id",)))
        assert used == a.budget, (used, a.budget)
        return curves

    if a.matched_control:  # per target: each requested condition with its own seed, the control included
        for ti, (name, params) in enumerate(targets):
            for ci, cond in enumerate(CONDITIONS):
                if cond not in a.conditions or cond in results[name]["runs"]:
                    continue
                t0 = time.time()
                curves = run_condition(cond, name, params, [(name, params)], 1000 * ci + ti)
                results[name]["runs"][cond] = curves[name]
                save()
                emit(dict(target_done=name, condition=cond, index=ti, of=len(targets),
                          minutes=round((time.time() - t0) / 60, 2)))
        emit(dict(all_done=True))
        pool.close()
        return

    for ci, cond in enumerate(CONDITIONS):
        if cond not in todo:
            continue
        if cond == "append_dr":
            curves = run_condition(cond, None, None, targets, 90)
            for name, _ in targets:
                results[name]["runs"][cond] = curves[name]
            save()
            continue
        for ti, (name, params) in enumerate(targets):
            if cond in results[name]["runs"]:
                continue
            tseed = int(name.rsplit("_", 1)[1]) if a.s2s_setting else ti  # sim2sim: one target per process
            curves = run_condition(cond, name, params, [(name, params)], 10 * ci + tseed)
            results[name]["runs"][cond] = curves[name]
            save()
    emit(dict(all_done=True))
    pool.close()
    if spool is not None:
        spool.close()


if __name__ == "__main__":
    main()
