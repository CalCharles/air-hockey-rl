"""Physics feasibility probes for DR parameter sets (no learning), used to pick DR ranges whose every environment is
solvable by CRL. Two necessary conditions of the goal-reaching task:

* mobility : can the paddle get to the falling puck? Lateral paddle travel (m) in 8 control steps of full action
             from rest. Combines paddle_damping (Box2D v *= max(0, 1 - 0.05 c): frozen at c >= 20), pid_kp / pid_ki
             and paddle_density. Existing DR evals: < 7 cm -> every set failed, > 13 cm -> essentially none did.
* reach    : can a well-timed full-speed strike send the puck up to the goals? Puck dropped from rest above the paddle,
             paddle drives straight up (full action) when the puck is within a trigger distance; best (most negative,
             i.e. furthest up the table) puck x over a grid of drop heights (up to 1.4 m: a returning juggle
             arrives fast) x trigger distances. The farthest lattice
             goal row is at x = -0.869 (hit = within 10 cm, so x <= -0.769 counts for that row).

Both are evaluated in the env exactly as training builds it (all4 sim + overrides, latency 0). Set the environment
variable CRL_PROBE_SIM=noisy to probe the noisy sim instead (the base sim unchanged: hist_len 4 smoothing, puck noise,
occlusions; 2 steps of action latency), as used by the sim2sim S2 setting.

    .venv/bin/python -m scripts.goal_conditioned_rl.dr_feasibility sweep --out runs/crl/dr_feasibility
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

FAR_ROW_X = -0.869
_ENV = None


def _env():
    global _ENV
    if _ENV is None:
        from scripts.goal_conditioned_rl.crl_env import load_sim_config, make_env

        cfg = load_sim_config()
        if os.environ.get("CRL_PROBE_SIM", "clean") == "noisy":
            _ENV = make_env(cfg, 0, 2)
        else:
            cfg["simulator_params"].update(hist_len=1, puck_noise=False, enable_random_occlusions=False)
            _ENV = make_env(cfg, 0, 0)
    return _ENV


def _apply(env, params):
    from airhockey.airhockey_base import get_box2d_simulator_fn

    for k, v in params.items():
        setattr(env.simulator_params, k, float(v))
    env.simulator = get_box2d_simulator_fn().from_dict(vars(env.simulator_params))


def centre_params():
    from scripts.goal_conditioned_rl.crl_env import load_sim_config
    from scripts.goal_conditioned_rl.dr_params import PARAMS

    sp = load_sim_config()["simulator_params"]
    return {k: float(sp[k]) for k in PARAMS}


def mobility(params, steps=8):
    env = _env()
    _apply(env, params)
    o, _ = env.reset(seed=0)
    y0 = float(o[13])
    for _ in range(steps):
        o, *_ = env.step(np.array([0.0, 1.0]))
    return float(o[13]) - y0


def _set_body(body, x, y, vx=0.0, vy=0.0):
    body.position = (y, -x)  # env (x, y) = Box2D (-by, bx)
    body.linearVelocity = (vy, -vx)
    body.angularVelocity = 0.0
    body.awake = True


def reach(params, drops=(0.15, 0.3, 0.6, 1.0, 1.4), triggers=(0.06, 0.1, 0.15, 0.2, 0.25, 0.3), horizon=120):
    """Furthest-up puck x (env frame, negative = up) reachable by a straight full-speed strike."""
    from scripts.goal_conditioned_rl.crl_env import puck_goal

    env = _env()
    _apply(env, params)
    best = np.inf
    for d in drops:
        for trig in triggers:
            env.reset(seed=0)
            pad = next(iter(env.simulator.paddles.values()))
            puck = next(iter(env.simulator.pucks.values()))
            px, py = -pad.position[1], pad.position[0]
            _set_body(puck, px - d, py)
            struck, hit_t, xmin = False, None, np.inf
            for t in range(horizon):
                pg = puck_goal(env)
                pad = next(iter(env.simulator.paddles.values()))
                gap = pg[0] - (-pad.position[1])  # negative: puck above the paddle
                if not struck and -gap < trig:
                    struck = True
                a = np.array([-1.0, 0.0]) if struck else np.array([1.0, 0.0])  # wait low, then drive up
                _, _, term, trunc, _ = env.step(a)
                pg = puck_goal(env)
                if struck:
                    xmin = min(xmin, float(pg[0]))
                if term:
                    break
            best = min(best, xmin)
    return float(best)


def probe(params):
    return dict(mobility=mobility(params), reach=reach(params))


def _pool_map(fn, items, workers):
    import multiprocessing as mp

    with mp.get_context("spawn").Pool(workers) as p:
        return p.map(fn, items, chunksize=max(1, len(items) // (workers * 4)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep"])
    ap.add_argument("--out", default="runs/crl/dr_feasibility")
    ap.add_argument("--n-random", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=64)
    a = ap.parse_args()
    from scripts.goal_conditioned_rl.dr_params import PARAMS

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c = centre_params()
    # one-at-a-time sweeps over -25 % .. +25 % (side wall capped at 1.0)
    grid = np.linspace(-0.25, 0.25, 11)
    items, meta = [], []
    for k in PARAMS:
        for g in grid:
            p = dict(c)
            p[k] = min(c[k] * (1 + g), 1.0) if k == "side_wall_restitution" else c[k] * (1 + g)
            items.append(p)
            meta.append((k, float(g)))
    rng = np.random.default_rng(0)
    rand = []
    for _ in range(a.n_random):
        p = {k: c[k] * (1 + rng.uniform(-0.25, 0.25)) for k in PARAMS}
        p["side_wall_restitution"] = min(p["side_wall_restitution"], 1.0)
        rand.append(p)
    res = _pool_map(probe, [c] + items + rand, a.workers)
    nominal, sweep, rnd = res[0], res[1:1 + len(items)], res[1 + len(items):]
    json.dump(dict(centre=c, nominal=nominal, sweep=[dict(param=m[0], rel=m[1], params=p, **r)
                                                     for m, p, r in zip(meta, items, sweep)],
                   random=[dict(params=p, **r) for p, r in zip(rand, rnd)]), open(out / "probes.json", "w"))
    print("nominal", nominal)
    for k in PARAMS:
        rows = [(m[1], r) for m, r in zip(meta, sweep) if m[0] == k]
        print(f"{k:24s} mobility " + " ".join(f"{r['mobility']:.3f}" for _, r in rows))
        print(f"{'':24s} reach    " + " ".join(f"{r['reach']:.3f}" for _, r in rows))


if __name__ == "__main__":
    main()


def box_corners(lo, hi):
    """All 2^10 corners of a box (dicts)."""
    import itertools

    from scripts.goal_conditioned_rl.dr_params import PARAMS

    return [{k: (hi[k] if b else lo[k]) for k, b in zip(PARAMS, bits)}
            for bits in itertools.product([0, 1], repeat=len(PARAMS))]


def worst_corner(lo, hi, workers=64):
    """Probes on every corner; returns (min mobility, its corner), (max reach, its corner)."""
    corners = box_corners(lo, hi)
    res = _pool_map(probe, corners, workers)
    mob = np.array([r["mobility"] for r in res])
    rea = np.array([r["reach"] for r in res])
    return dict(min_mobility=float(mob.min()), mob_corner=corners[int(mob.argmin())],
                max_reach=float(rea.max()), reach_corner=corners[int(rea.argmax())],
                frac_corners_mob_lt_010=float(np.mean(mob < 0.10)), frac_corners_reach_fail=float(np.mean(rea > -0.769)))
