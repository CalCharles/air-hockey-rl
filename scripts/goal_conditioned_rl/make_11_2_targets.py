"""In-distribution target environments for the many-target 11.2 run: draws from box A's training sampler
(train_jg0_dr's DRSpace.sample_train: uniform in the box, rejecting the held-out test/val neighbourhoods), so every
target lies where the DR policies were trained. Written in specialists.json's format ({name: {"params": {...}}}).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.make_11_2_targets \\
        --run runs/crl/jg0_drfeas/baseline_s0 --n 50 --out runs/crl/adapt_11_2_many/targets_id50.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/crl/jg0_drfeas/baseline_s0", help="any box-A run (same DR space)")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20261203)
    ap.add_argument("--out", default="runs/crl/adapt_11_2_many/targets_id50.json")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from scripts.goal_conditioned_rl.crl_env import load_sim_config
    from scripts.goal_conditioned_rl.dr_params import PARAMS, DRSpace

    run = Path(a.run)
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    sim = load_sim_config()["simulator_params"]
    sim.update(cfg.get("sim_overrides") or {})
    dr = cfg.get("dr", {}) or {}
    space = DRSpace(sim, scale=float(dr.get("scale", 0.25)), excluded_fraction=float(dr.get("excluded_fraction", 0.15)),
                    ranges=dr.get("ranges") or None)
    sets = json.loads((run / "dr_sets.json").read_text())["sets"]
    assert np.allclose(space.from_u(space.test_u), np.asarray(sets["test_id"]), rtol=1e-5), "DR space differs"
    vals = space.sample_train(np.random.default_rng(a.seed), a.n)
    u = space.to_u(vals)
    assert np.all(np.abs(u) <= 1 + 1e-9), "target outside box A"
    d = space._min_holdout_dist(u)
    assert np.all(d > space.r_excl), "target inside a held-out neighbourhood"
    out = {f"id{i:03d}": dict(params={k: float(v) for k, v in zip(PARAMS, row)}, u=[round(float(x), 4) for x in ui],
                              min_holdout_dist=round(float(di), 4))
           for i, (row, ui, di) in enumerate(zip(vals, u, d))}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"{len(out)} targets -> {a.out}; |u| max {np.abs(u).max():.3f}; holdout distance min {d.min():.3f} "
          f"(r_excl {space.r_excl:.3f}); paddle_damping {vals[:, PARAMS.index('paddle_damping')].min():.2f}–"
          f"{vals[:, PARAMS.index('paddle_damping')].max():.2f}")


if __name__ == "__main__":
    main()
