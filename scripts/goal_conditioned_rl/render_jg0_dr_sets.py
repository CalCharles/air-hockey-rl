"""Lattice overlay GIF of a train_jg0_dr.py policy in ONE chosen DR parameter set: one puck launch commanded toward
each of the 35 lattice goals, all drawn on one table (puck = filled disc, paddle = ring, x = dropped, thick ring =
hit). Same goals / launch seed / deterministic vote as the trainer's eval; the context is built the trainer's way
(encoder: mu of a T-step random pre-roll in the same instance; oracle: relative true parameters; none: empty).

    .venv/bin/python -m scripts.goal_conditioned_rl.render_jg0_dr_sets --run runs/crl/jg0_dr_context/oracle_actor_critic_s0 \
        --set paddle_damping=21 --label "paddle_damping 21" --out runs/crl/gifs/dr_sets/oracle_pd21.gif
"""
from __future__ import annotations

import argparse
import colorsys
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="train_jg0_dr run dir (config.yaml, dr_sets.json, checkpoints)")
    ap.add_argument("--policy", default="best_policy", help="checkpoint stem in the run dir")
    ap.add_argument("--set", nargs="*", default=[], help="parameter overrides name=value (others at the centre)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--launch", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=600)
    ap.add_argument("--width", type=int, default=360)
    ap.add_argument("--trail", type=int, default=60)
    a = ap.parse_args()

    import flax
    import jax
    import jax.numpy as jnp

    from airhockey.airhockey_base import get_box2d_simulator_fn
    from airhockey.renderers import AirHockeyRenderer
    from scripts.goal_conditioned_rl import jg0, jg0_ctx
    from scripts.goal_conditioned_rl.context_encoder import ContextModel
    from scripts.goal_conditioned_rl.crl_env import load_sim_config, make_env, policy_state, puck_goal
    from scripts.goal_conditioned_rl.render_crl_gifs import _save_gif
    from scripts.goal_conditioned_rl.train_jg0 import RADIUS, lattice_goals
    from scripts.goal_conditioned_rl.train_jg0_dr import newest_frame

    run = Path(a.run)
    rcfg = yaml.safe_load((run / "config.yaml").read_text())
    dr = json.loads((run / "dr_sets.json").read_text())
    names, centre = dr["params"], np.array(dr["centre"])
    scale = float((rcfg.get("dr") or {}).get("scale", 0.25))
    params = dict(zip(names, centre.tolist()))
    for s in a.set:
        k, v = s.split("=")
        assert k in params, k
        params[k] = float(v)
    vals = np.array([params[k] for k in names])
    source = (rcfg.get("context") or {}).get("source", "none")
    T = int(rcfg.get("preroll_steps", 100))

    ckpt = run / f"{a.policy}.msgpack"
    payload_cfg = flax.serialization.msgpack_restore(ckpt.read_bytes())["config"]
    actor = (jg0_ctx.CtxLearner if "ctx_dim" in payload_cfg else jg0.Learner).load(ckpt)
    ctx_dim = int(payload_cfg.get("ctx_dim", 0))

    sim_fn = get_box2d_simulator_fn()
    cfg = load_sim_config(max_timesteps=7000)
    for k, v in (rcfg.get("sim_overrides") or {}).items():
        cfg["simulator_params"][k] = v
    latency = int(rcfg.get("action_latency", 0))

    def build(seed):
        e = make_env(dict(cfg, max_timesteps=a.horizon + 1), seed, latency)
        for k, v in params.items():
            setattr(e.simulator_params, k, float(v))
        e.simulator = sim_fn.from_dict(vars(e.simulator_params))
        return e

    # context
    if source == "oracle":
        h = ((vals / centre) - 1) / scale
    elif source == "encoder":
        cm = ContextModel(dict((rcfg.get("context") or {}).get("encoder") or {}, context_len=T))
        st = cm.init(0)
        st = flax.serialization.from_state_dict(jax.device_get(st), flax.serialization.msgpack_restore(
            (run / f"{a.policy}_encoder.msgpack").read_bytes()))
        e = build(123)
        prng = np.random.default_rng(500_000)
        o, _ = e.reset(seed=500_000)
        la = np.zeros(2, np.float32)
        S, A, SN = [], [], []
        for _ in range(T):
            act = prng.uniform(-1, 1, 2).astype(np.float32)
            S.append(policy_state(o, la))
            A.append(act)
            o, _, term, trunc, _ = e.step(act)
            SN.append(newest_frame(o))
            la = act
            if term or trunc:
                o, _ = e.reset(seed=int(prng.integers(2**31)))
                la = np.zeros(2, np.float32)
        mu, _ = cm.mu_logstd(st, jnp.asarray(np.array(S))[None], jnp.asarray(np.array(A))[None],
                             jnp.asarray(np.array(SN))[None])
        h = np.asarray(mu)[0]
    else:
        h = np.zeros(0)
    h = np.asarray(h, np.float32)
    assert len(h) == ctx_dim, (len(h), ctx_dim)

    goals = np.asarray(lattice_goals(5, 7), np.float32)
    n, seed = len(goals), 900_000 + a.launch
    envs, obs = [], []
    for _ in range(n):
        e = build(seed)
        o, _ = e.reset(seed=seed)
        envs.append(e)
        obs.append(o)
    rend = AirHockeyRenderer(envs[0], orientation="vertical", show_target_position=False, show_acceleration_arrow=False)
    bg = cv2.cvtColor(cv2.rotate(rend.air_hockey_table_img.copy(), cv2.ROTATE_90_COUNTERCLOCKWISE), cv2.COLOR_BGR2RGB)
    sc = a.width / bg.shape[1]
    bg = cv2.resize(bg, (a.width, int(round(bg.shape[0] * sc))))
    head = 62
    hz = int(getattr(envs[0].simulator, "time_frequency", 20))
    cols = [tuple(int(255 * c) for c in colorsys.hsv_to_rgb(i / n, 0.85, 0.9)) for i in range(n)]

    def px(x, y):
        u, v = rend.world_xy_to_output_pixel(float(x), float(y))
        return int(round(u * sc)), int(round(v * sc)) + head

    r_goal, r_puck = int(RADIUS * rend.ppm * sc), max(2, int(envs[0].puck_radius * rend.ppm * sc))
    r_pad = max(3, int(envs[0].paddle_radius * rend.ppm * sc))
    last = np.zeros((n, 2), np.float32)
    alive, hit, dropped = np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    trails, paddles, frames = [[] for _ in range(n)], [None] * n, []
    changed = ", ".join(s for s in a.set) or "all parameters at the centre"
    for t in range(1, a.horizon + 1):
        S = np.stack([np.concatenate([policy_state(obs[i], last[i]), h]) for i in range(n)]).astype(np.float32)
        A = np.clip(np.asarray(actor.sample_actions(jnp.asarray(S), jnp.asarray(goals))), -1, 1).astype(np.float32)
        for i in np.flatnonzero(alive):
            o, _, term, trunc, _ = envs[i].step(A[i])
            obs[i], last[i] = o, A[i]
            pg = puck_goal(envs[i])
            trails[i].append(px(pg[0], pg[1]))
            pad = next(iter(envs[i].simulator.paddles.values()))
            paddles[i] = px(-pad.position[1], pad.position[0])
            hit[i] |= float(np.linalg.norm(pg[:2] - goals[i, :2])) < RADIUS
            if term or trunc:
                alive[i] = False
                dropped[i] = bool(term)
        f = np.full((bg.shape[0] + head, bg.shape[1], 3), 255, np.uint8)
        f[head:] = bg
        for i in range(n):
            cv2.circle(f, px(*goals[i, :2]), r_goal, cols[i], 2 if hit[i] else 1, cv2.LINE_AA)
            tr = trails[i][-a.trail:]
            if len(tr) > 1:
                cv2.polylines(f, [np.array(tr, np.int32)], False, cols[i], 1, cv2.LINE_AA)
        for i in range(n):
            if not trails[i]:
                continue
            if dropped[i]:
                cv2.drawMarker(f, trails[i][-1], cols[i], cv2.MARKER_TILTED_CROSS, 8, 2)
                continue
            cv2.circle(f, paddles[i], r_pad, cols[i], 1, cv2.LINE_AA)
            cv2.circle(f, trails[i][-1], r_puck, cols[i], -1, cv2.LINE_AA)
            cv2.circle(f, trails[i][-1], r_puck, (0, 0, 0), 1, cv2.LINE_AA)
        fn = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(f, a.label, (4, 14), fn, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(f, changed[:60], (4, 30), fn, 0.34, (60, 60, 60), 1, cv2.LINE_AA)
        cv2.putText(f, f"t = {t / hz:5.2f} s   hit: {hit.sum()}/{n}   dropped: {dropped.sum()}/{n}", (4, 46), fn, 0.42,
                    (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(f, "puck = disc, paddle = ring, x = dropped", (4, 58), fn, 0.32, (90, 90, 90), 1, cv2.LINE_AA)
        frames.append(f)
        if not alive.any():
            break
    frames += [frames[-1]] * 20
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    _save_gif(frames, a.out, fps=hz)
    print(json.dumps(dict(out=a.out, label=a.label, set=a.set, hit=int(hit.sum()), dropped=int(dropped.sum()),
                          n=n, steps=len(frames) - 20)))


if __name__ == "__main__":
    main()
