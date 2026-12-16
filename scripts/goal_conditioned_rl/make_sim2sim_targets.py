"""Sim2sim ID / OOD partition of Box A and the adaptation target environments (plan:
notes/scratch/experiments/2026-12-09_06-51_crl-sim2sim-id-ood-noisy-scaling-plan.md).

Box A (notes 2026-11-30_06-20) in box coordinates u in [-1, 1]^10:
  ID  = |u| <= 0.6 on every parameter (central 60 % of each range)  -> the pretraining DR box
  OOD = 0.6 < |u| <= 1 on at least one parameter (outer 20 % bands)
Every point of Box A passes the clean-sim feasibility probes (all corners pass, probes monotone), so ID and OOD are
feasible in the clean sim by construction.

Targets (5 per setting, fixed seeds):
  s1_id   ID points, clean sim
  s1_ood  OOD points, clean sim, graded by k = number of parameters in an edge band: 2 at k = 1, 2 at k = 3, 1 at
          k = 10; the other parameters uniform in the ID core
  s2      ID points, noisy sim (the base sim unchanged: hist_len 4, puck noise; action latency 2)
S2 feasibility: every S2 candidate is probed in the noisy sim (dr_feasibility, CRL_PROBE_SIM=noisy) and kept only
if it passes the clean-sim limits (mobility >= 10 cm with 2 extra steps for the latency, reach <= -0.58). The ID
box's 1024 corners are probed in the noisy sim too, for the record.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.make_sim2sim_targets --out configs/crl/sim2sim/targets.json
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

from scripts.goal_conditioned_rl.dr_params import PARAMS  # noqa: E402

BOX_A = {"paddle_density": (2250.0, 3750.0), "puck_damping": (0.0825, 0.1375), "gravity": (-0.9125, -0.5475),
         "side_wall_restitution": (0.675, 1.0), "end_wall_restitution": (0.4125, 0.6875),
         "puck_restitution": (1.073, 1.57825), "pid_kp": (6778.5, 11297.5), "pid_ki": (1446.525, 2410.875),
         "paddle_damping": (12.75, 15.0), "puck_density": (2250.0, 3750.0)}
CORE = 0.6
LO = np.array([BOX_A[k][0] for k in PARAMS])
HI = np.array([BOX_A[k][1] for k in PARAMS])
MID, HALF = (LO + HI) / 2, (HI - LO) / 2
MIN_MOBILITY, MAX_REACH = 0.10, -0.58


def from_u(u):
    return MID + np.asarray(u) * HALF


def id_ranges():
    return {k: [float(MID[i] - CORE * HALF[i]), float(MID[i] + CORE * HALF[i])] for i, k in enumerate(PARAMS)}


def as_dict(v):
    return {k: float(x) for k, x in zip(PARAMS, v)}


def _noisy_probe(params):
    from scripts.goal_conditioned_rl import dr_feasibility as f

    return dict(mobility=f.mobility(params), mobility_10=f.mobility(params, steps=10), reach=f.reach(params))


def noisy_probes(items, workers):
    os.environ["CRL_PROBE_SIM"] = "noisy"  # inherited by the spawned pool workers
    from scripts.goal_conditioned_rl import dr_feasibility as f

    try:
        return f._pool_map(_noisy_probe, items, workers)
    finally:
        os.environ.pop("CRL_PROBE_SIM", None)


def clean_probes(items, workers):
    from scripts.goal_conditioned_rl import dr_feasibility as f

    os.environ.pop("CRL_PROBE_SIM", None)
    return f._pool_map(_noisy_probe, items, workers)  # same probe set; clean env since the variable is unset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="configs/crl/sim2sim/targets.json")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--skip-corners", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    D = len(PARAMS)

    s1_id = {f"s1_id_{i}": as_dict(from_u(rng.uniform(-CORE, CORE, D))) for i in range(a.n)}

    ood, ood_meta = {}, {}
    ks = [1, 1, 3, 3, 10][:a.n]
    for i, k in enumerate(ks):
        u = rng.uniform(-CORE, CORE, D)
        edge = sorted(rng.choice(D, k, replace=False).tolist())
        u[edge] = rng.choice([-1.0, 1.0], k) * rng.uniform(CORE, 1.0, k)
        name = f"s1_ood_{i}"
        ood[name] = as_dict(from_u(u))
        ood_meta[name] = dict(k=k, edge_params=[PARAMS[j] for j in edge], u=[round(float(x), 4) for x in u])

    # S2: ID points that pass the probes in the noisy sim
    cands = [as_dict(from_u(rng.uniform(-CORE, CORE, D))) for _ in range(4 * a.n)]
    nominal = {k: float(v) for k, v in zip(PARAMS, [3000.0, 0.11, -0.73, 0.9, 0.55, 1.2626, 9038.0, 1928.7, 17.0,
                                                       3000.0])}
    res = noisy_probes(cands + [nominal], a.workers)
    nominal_noisy, res = res[-1], res[:-1]
    s2, s2_probe, rejected = {}, {}, []
    for c, r in zip(cands, res):
        ok = r["mobility_10"] >= MIN_MOBILITY and r["reach"] <= MAX_REACH
        if ok and len(s2) < a.n:
            name = f"s2_{len(s2)}"
            s2[name], s2_probe[name] = c, r
        elif not ok:
            rejected.append(dict(params=c, **r))
    assert len(s2) == a.n, f"only {len(s2)} feasible S2 candidates"
    nominal_clean = clean_probes([nominal], 1)[0]

    corners = None
    if not a.skip_corners:
        from scripts.goal_conditioned_rl.dr_feasibility import box_corners

        r = id_ranges()
        cs = box_corners({k: v[0] for k, v in r.items()}, {k: v[1] for k, v in r.items()})
        cr = noisy_probes(cs, a.workers)
        mob10 = np.array([x["mobility_10"] for x in cr])
        rea = np.array([x["reach"] for x in cr])
        corners = dict(n=len(cs), min_mobility_10=float(mob10.min()), max_reach=float(rea.max()),
                       frac_mobility_10_lt_010=float(np.mean(mob10 < MIN_MOBILITY)),
                       frac_reach_gt_058=float(np.mean(rea > MAX_REACH)),
                       mob_worst=cs[int(mob10.argmin())], reach_worst=cs[int(rea.argmax())])

    out = dict(
        doc=__doc__.split("\n\n")[0], seed=a.seed, box_a={k: list(v) for k, v in BOX_A.items()}, id_ranges=id_ranges(),
        core=CORE,
        sims=dict(clean=dict(sim_overrides=dict(hist_len=1, puck_noise=False), action_latency=0),
                  noisy=dict(sim_overrides=dict(hist_len=4, puck_noise=True), action_latency=2)),
        settings=dict(s1_id=dict(sim="clean", targets=s1_id), s1_ood=dict(sim="clean", targets=ood, meta=ood_meta),
                      s2=dict(sim="noisy", targets=s2, probes=s2_probe)),
        noisy_feasibility=dict(rule=f"mobility over 10 steps >= {MIN_MOBILITY} m and reach <= {MAX_REACH}",
                               nominal_noisy=nominal_noisy, nominal_clean=nominal_clean, s2_rejected=rejected,
                               id_box_corners_noisy=corners))
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps(dict(nominal_clean=nominal_clean, nominal_noisy=nominal_noisy, s2_probes=s2_probe,
                          s2_rejected=len(rejected), corners={k: v for k, v in (corners or {}).items()
                                                               if not k.endswith("worst")}), indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
