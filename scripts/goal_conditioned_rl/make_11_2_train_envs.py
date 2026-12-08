"""Source-sim reference for the many-target 11.2 run: environments each pretrained run actually trained on.

train_jg0_dr draws every round's lane parameters with DRSpace.sample_train(default_rng([seed, 31]), lanes), one call
per round and no other use of that generator, so the exact training environments can be regenerated. The checkpoint
we adapt and evaluate (best_policy) was saved after round best["round"], so it has trained on rounds 1..best_round
(500 environments each). For every run this writes n environments drawn uniformly (without replacement, fixed seed)
from those, in specialists.json's format, for adapt_warm_jg0_dr.py --eval-only --all-targets. It also reports how far
the many-target targets are from that run's training environments (box-L2 in u, each parameter in [-1, 1]).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.make_11_2_train_envs --n 34
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
ARMS = ("baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/crl/jg0_drfeas")
    ap.add_argument("--n", type=int, default=34)
    ap.add_argument("--seed", type=int, default=20261204, help="which training environments are picked")
    ap.add_argument("--targets-file", default="runs/crl/adapt_11_2_many/targets_id50.json")
    ap.add_argument("--n-targets", type=int, default=34, help="distance report for the first n targets")
    ap.add_argument("--out", default="runs/crl/adapt_11_2_many/source_train_envs")
    a = ap.parse_args()
    sys.path.insert(0, str(REPO))
    from scripts.goal_conditioned_rl.crl_env import load_sim_config
    from scripts.goal_conditioned_rl.dr_params import PARAMS, DRSpace

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    T = json.loads(Path(a.targets_file).read_text())
    tnames = sorted(T)[:a.n_targets]
    report = {}
    for arm in ARMS:
        for s in range(3):
            run = Path(a.src) / f"{arm}_s{s}"
            cfg = yaml.safe_load((run / "config.yaml").read_text())
            sim = load_sim_config()["simulator_params"]
            sim.update(cfg.get("sim_overrides") or {})
            dr = cfg.get("dr", {}) or {}
            space = DRSpace(sim, scale=float(dr.get("scale", 0.25)),
                            excluded_fraction=float(dr.get("excluded_fraction", 0.15)), ranges=dr.get("ranges") or None)
            sets = json.loads((run / "dr_sets.json").read_text())["sets"]
            assert np.allclose(space.from_u(space.test_u), np.asarray(sets["test_id"]), rtol=1e-5), "DR space differs"
            start = json.loads((run / "train.log").read_text().splitlines()[0])
            seed, lanes = int(start["seed"]), int(cfg["lanes"])
            log = (run / "train.log").read_text()
            best_round = int(re.findall(r'"new_best": \{[^}]*"round": (\d+)', log)[-1])
            rng = np.random.default_rng([seed, 31])
            vals = np.stack([space.sample_train(rng, lanes) for _ in range(best_round)])  # [round, lane, dim]
            flat = vals.reshape(-1, vals.shape[-1])
            pick = np.sort(np.random.default_rng([a.seed, seed]).choice(len(flat), a.n, replace=False))
            u_all = space.to_u(flat)
            envs = {}
            for i in pick:
                rnd, lane = divmod(int(i), lanes)
                envs[f"train_r{rnd + 1:02d}_l{lane:03d}"] = dict(
                    params={k: float(v) for k, v in zip(PARAMS, flat[i])}, round=rnd + 1, lane=lane,
                    u=[round(float(x), 4) for x in u_all[i]])
            (out / f"{arm}_s{s}_envs.json").write_text(json.dumps(envs, indent=1))
            tu = space.to_u(np.array([[T[n]["params"][k] for k in PARAMS] for n in tnames]))
            d = np.sqrt(((tu[:, None] - u_all[None]) ** 2).sum(-1)).min(1)
            report[f"{arm}_s{s}"] = dict(seed=seed, best_round=best_round, n_train_envs=len(flat),
                                         target_nearest_train=dict(min=round(float(d.min()), 3),
                                                                   median=round(float(np.median(d)), 3),
                                                                   max=round(float(d.max()), 3)),
                                         picked_rounds=sorted(int(r["round"]) for r in envs.values()))
            print(f"{arm}_s{s}: best round {best_round} -> {len(flat)} training envs; picked {a.n}; first "
                  f"{len(tnames)} targets' nearest training env: min {d.min():.2f} median {np.median(d):.2f} "
                  f"max {d.max():.2f}")
    (out / "train_envs_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
