"""Summary of the many-target 11.2 run (run_adapt_11_2_many.sh).

hit10 = % of eval episodes (one goal x one launch, 600 steps) in which the puck comes within 10 cm of the commanded
goal; LEFT = the 15 adapted goals, RIGHT = the 15 held-out goals. Per run, each target has: before; adapted
(append_target: 20k target-sim steps on the LEFT goals, 2000 updates); control (append_dr: 20k box-A DR steps,
2000 updates, own seed). Each seed's numbers are first averaged over the targets; arms report mean +- std err over
seeds (the unit), and "all arms" pools the 12 runs.

Tables: 1. raw hit10 (before / adapted / control, left and right); 2. delta = after - before; 3. adapted - control
with a t 95 % interval over seeds, and how many seeds and targets have a positive difference.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_2_many --root runs/crl/adapt_11_2_many
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic")
NAMES = {"baseline": "baseline (no context)", "ctx_critic": "h → critic", "ctx_actor_critic": "h → actor + critic",
         "oracle_actor_critic": "oracle → actor + critic"}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
       11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131}
KEYS = ("bL", "bR", "aL", "aR", "cL", "cR")


def load_run(d: Path):
    f = d / "results.json"
    if not f.exists():
        return {}
    res = json.loads(f.read_text())
    out = {}
    for t, r in res.items():
        runs = r.get("runs", {})
        if "before" not in r or "append_target" not in runs or "append_dr" not in runs:
            continue
        b, a, c = r["before"], runs["append_target"][-1], runs["append_dr"][-1]
        out[t] = dict(bL=b["left_hit10"], bR=b["right_hit10"], aL=a["left_hit10"], aR=a["right_hit10"],
                      cL=c["left_hit10"], cR=c["right_hit10"])
        out[t] = {k: 100 * v for k, v in out[t].items()}
    return out


def ms(x):
    x = np.asarray(x, float)
    if len(x) == 0:
        return "-"
    se = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else float("nan")
    return f"{x.mean():.1f} ± {se:.1f}"


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return "-"
    h = T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))
    return f"[{x.mean() - h:+.1f}, {x.mean() + h:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_2_many")
    a = ap.parse_args()
    root = Path(a.root)
    runs = {}  # (arm, seed) -> {target: dict}
    for arm in ARMS:
        for d in sorted(root.glob(f"{arm}_s[0-9]")):
            r = load_run(d)
            if r:
                runs[(arm, int(d.name[-1]))] = r
    if not runs:
        print("no finished targets yet")
        return
    n_targets = len(json.loads((root / "targets_id50.json").read_text())) if (root / "targets_id50.json").exists() \
        else max(len(v) for v in runs.values())

    groups = {arm: [k for k in runs if k[0] == arm] for arm in ARMS}
    groups = {g: ks for g, ks in groups.items() if ks}
    groups["all"] = list(runs)
    NAMES["all"] = f"all arms ({len(runs)} runs)"

    def seed_means(keys):  # per run: mean over its targets
        return {k: {m: float(np.mean([t[m] for t in runs[k].values()])) for m in KEYS} for k in keys}

    out = ["# Spec 11.2 over many in-distribution targets: adapted (append_target) vs matched no-target control", "",
           "hit10 % (puck within 10 cm of the goal in a 600-step episode). LEFT = 15 adapted goals, RIGHT = 15 "
           "held-out goals. Per seed: mean over targets; then mean ± std err over seeds (arms: n = 3; all arms: "
           "n = 12 runs).", "",
           "## Progress", "", "| run | targets finished |", "|---|---|"]
    for k in sorted(runs):
        out.append(f"| {k[0]}_s{k[1]} | {len(runs[k])} / {n_targets} |")

    out += ["", "## 1. Raw hit10 (%)", "",
            "| arm | before: left / right | adapted: left / right | control: left / right |", "|---|---|---|---|"]
    for g, ks in groups.items():
        s = seed_means(ks)
        col = lambda m: ms([s[k][m] for k in ks])
        out.append(f"| {NAMES[g]} | {col('bL')} / {col('bR')} | {col('aL')} / {col('aR')} | {col('cL')} / {col('cR')} |")

    out += ["", "## 2. Δ = after − before (hit10 points)", "",
            "| arm | adapted: Δ left / Δ right | control: Δ left / Δ right |", "|---|---|---|"]
    for g, ks in groups.items():
        s = seed_means(ks)
        d = lambda m, b: ms([s[k][m] - s[k][b] for k in ks])
        out.append(f"| {NAMES[g]} | {d('aL', 'bL')} / {d('aR', 'bR')} | {d('cL', 'bL')} / {d('cR', 'bR')} |")

    out += ["", "## 3. Adapted − control (hit10 points, after adaptation)", "",
            "95 % interval: t over seeds. Seeds > 0: seeds whose target-mean difference is positive. Targets > 0: "
            "targets whose difference, averaged over the group's runs, is positive.", "",
            "| arm | left: mean ± se | left 95 % CI | left seeds > 0 | left targets > 0 | right: mean ± se | "
            "right 95 % CI | right seeds > 0 | right targets > 0 |", "|---|---|---|---|---|---|---|---|---|"]
    for g, ks in groups.items():
        s = seed_means(ks)
        cells = []
        for side in ("L", "R"):
            per_seed = [s[k]["a" + side] - s[k]["c" + side] for k in ks]
            common = sorted(set.intersection(*[set(runs[k]) for k in ks]))
            per_t = [np.mean([runs[k][t]["a" + side] - runs[k][t]["c" + side] for k in ks]) for t in common]
            cells += [ms(per_seed), ci(per_seed), f"{sum(x > 0 for x in per_seed)} / {len(per_seed)}",
                      f"{sum(x > 0 for x in per_t)} / {len(per_t)}"]
        out.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")

    text = "\n".join(out) + "\n"
    (root / "summary.md").write_text(text)
    print(text)

    try:  # per-target scatter of adapted - control, left vs right, per arm (mean over seeds)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        arms = [g for g in groups if g != "all"]
        fig, axes = plt.subplots(1, len(arms), figsize=(4.2 * len(arms), 4.2), squeeze=False)
        for ax, g in zip(axes[0], arms):
            ks = groups[g]
            common = sorted(set.intersection(*[set(runs[k]) for k in ks]))
            xl = [np.mean([runs[k][t]["aL"] - runs[k][t]["cL"] for k in ks]) for t in common]
            yr = [np.mean([runs[k][t]["aR"] - runs[k][t]["cR"] for k in ks]) for t in common]
            ax.axhline(0, color="0.6", lw=0.8)
            ax.axvline(0, color="0.6", lw=0.8)
            ax.scatter(xl, yr, s=14, alpha=0.75)
            ax.set_title(NAMES[g], fontsize=10)
            ax.set_xlabel("left: adapted − control (pts)")
            ax.set_ylabel("right: adapted − control (pts)")
        fig.tight_layout()
        (root / "plots").mkdir(exist_ok=True)
        fig.savefig(root / "plots" / "effect_scatter.png", dpi=130)
    except Exception as e:  # noqa: BLE001 - the tables are the deliverable
        print(f"plot skipped: {e}")


if __name__ == "__main__":
    main()
