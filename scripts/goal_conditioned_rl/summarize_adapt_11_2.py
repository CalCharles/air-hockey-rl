"""Summary of spec 11.2 (adapt_jg0_dr.py runs): left (adapted) vs right (held-out) goals, before vs after
parameter-space adaptation, per arm and update budget.

    .venv/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_2 --root runs/crl/adapt_11_2

Writes <root>/summary.md and <root>/plots/{adapt_curves,goal_delta_grid}.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic"]
LABEL = {"baseline": "baseline (no context)", "ctx_critic": "h → critic", "ctx_actor_critic": "h → actor + critic",
         "oracle_actor_critic": "oracle → actor + critic"}
COLOR = {"baseline": "#257de0", "ctx_critic": "#f47230", "ctx_actor_critic": "#00b894",
         "oracle_actor_critic": "#f2a600"}
MARKER = {"baseline": "o", "ctx_critic": "s", "ctx_actor_critic": "^", "oracle_actor_critic": "D"}


def load(root):
    data = {}  # arm -> list of (seed, target, rec)
    for d in sorted(root.glob("*_s*")):
        f = d / "results.json"
        if not f.exists():
            continue
        arm, seed = d.name.rsplit("_s", 1)
        for tk, rec in json.loads(f.read_text()).items():
            data.setdefault(arm, []).append((int(seed), tk, rec))
    return data


def ms(x):
    x = np.asarray(x, float) * 100
    return f"{x.mean():.1f} ± {x.std():.1f}" if len(x) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_2")
    a = ap.parse_args()
    root = Path(a.root)
    data = load(root)
    arms = [x for x in ARMS if x in data]
    budgets = sorted({int(u) for arm in arms for _, _, r in data[arm] for u in r.get("runs", {})})
    lines = ["# Spec 11.2: parameter-space adaptation on the left goals, evaluated on left vs right", "",
             "hit10 (%) in the target sim, mean ± std over (seed, target) pairs; left = 15 adapted goals, right = 15 "
             "held-out goals (middle column unused); 20 launches per goal. After = end of the 20k-transition budget.",
             ""]
    for U in budgets:
        lines += [f"## {U} gradient updates", "",
                  "| arm | n | left before | left after | Δ left | right before | right after | Δ right |",
                  "|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            rows = [(r["before"], r["runs"][str(U)][-1]) for _, _, r in data[arm] if str(U) in r.get("runs", {})]
            if not rows:
                continue
            lb, la = [b["left_hit10"] for b, _ in rows], [x["left_hit10"] for _, x in rows]
            rb, ra = [b["right_hit10"] for b, _ in rows], [x["right_hit10"] for _, x in rows]
            lines.append(f"| {LABEL[arm]} | {len(rows)} | {ms(lb)} | {ms(la)} | {ms(np.subtract(la, lb))} | "
                         f"{ms(rb)} | {ms(ra)} | {ms(np.subtract(ra, rb))} |")
        lines.append("")
    # per target (all arms pooled) to show the spread across target sims
    lines += ["## per target (arms and seeds pooled)", "",
              "| target | U | left before | left after | right before | right after |", "|---|---|---|---|---|---|"]
    tks = sorted({tk for arm in arms for _, tk, _ in data[arm]})
    for tk in tks:
        for U in budgets:
            rows = [(r["before"], r["runs"][str(U)][-1]) for arm in arms for _, t, r in data[arm]
                    if t == tk and str(U) in r.get("runs", {})]
            if rows:
                lines.append(f"| {tk} | {U} | {ms([b['left_hit10'] for b, _ in rows])} | "
                             f"{ms([x['left_hit10'] for _, x in rows])} | {ms([b['right_hit10'] for b, _ in rows])} | "
                             f"{ms([x['right_hit10'] for _, x in rows])} |")
    lines.append("")
    (root / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.titlesize": 11})
    # curves: rows = side, cols = budget
    fig, axes = plt.subplots(2, len(budgets), figsize=(4.2 * len(budgets), 7), sharex=True, sharey=True,
                             squeeze=False)
    for ci, U in enumerate(budgets):
        for ri, side in enumerate(("left", "right")):
            ax = axes[ri, ci]
            for arm in arms:
                curves = []
                for _, _, r in data[arm]:
                    if str(U) not in r.get("runs", {}):
                        continue
                    xs = [0] + [c["transitions"] for c in r["runs"][str(U)]]
                    curves.append([r["before"][f"{side}_hit10"]] + [c[f"{side}_hit10"] for c in r["runs"][str(U)]])
                if not curves:
                    continue
                m = np.mean(curves, 0) * 100
                ax.plot(np.array(xs) / 1000, m, color=COLOR[arm], marker=MARKER[arm], ms=7, lw=2, label=LABEL[arm],
                        markeredgecolor="white", markeredgewidth=1.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_ylim(0, 100)
            if ri == 0:
                ax.set_title(f"{U} gradient updates")
            if ri == 1:
                ax.set_xlabel("target-sim transitions (k)")
            if ci == 0:
                ax.set_ylabel(f"{'LEFT (adapted)' if side == 'left' else 'RIGHT (held out)'} goals: hit10 (%)")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle("Adapt on left goals: hit10, mean over seeds × targets")
    fig.tight_layout()
    fig.savefig(plots / "adapt_curves.png", dpi=130)
    plt.close(fig)

    # per-goal change on the 5 x 7 lattice (after - before), arms x budgets
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, axes = plt.subplots(len(arms), len(budgets), figsize=(3.4 * len(budgets), 2.9 * len(arms)), squeeze=False)
    for ri, arm in enumerate(arms):
        for ci, U in enumerate(budgets):
            ax = axes[ri, ci]
            grid = np.full(35, np.nan)
            acc = {}
            for _, _, r in data[arm]:
                if str(U) not in r.get("runs", {}):
                    continue
                aft = r["runs"][str(U)][-1]["per_goal_hit10"]
                for g, v in r["before"]["per_goal_hit10"].items():
                    acc.setdefault(int(g), []).append(aft[g] - v)
            for g, v in acc.items():
                grid[g] = np.mean(v) * 100
            im = ax.imshow(grid.reshape(5, 7), cmap=cmap, vmin=-60, vmax=60)
            for g in range(35):
                if not np.isnan(grid[g]):
                    ax.text(g % 7, g // 7, f"{grid[g]:+.0f}", ha="center", va="center", fontsize=7, color="#191919")
            ax.axvline(3, color="#9c9c9c", lw=0.8, ls=":")
            ax.set_xticks([])
            ax.set_yticks([])
            if ri == 0:
                ax.set_title(f"{U} updates")
            if ci == 0:
                ax.set_ylabel(LABEL[arm], fontsize=9)
    fig.colorbar(im, ax=axes, shrink=0.6, label="Δ hit10 (points), after − before")
    fig.suptitle("Per-goal Δ hit10 (top row = far end; left 3 columns adapted)")
    fig.savefig(plots / "goal_delta_grid.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
