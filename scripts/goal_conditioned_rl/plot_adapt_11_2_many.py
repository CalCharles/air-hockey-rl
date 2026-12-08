"""Bar charts for the many-target 11.2 run, matching tables 1-3 of summarize_adapt_11_2_many: per arm, each seed is
averaged over its finished targets; bars are mean over seeds, error bars ± std err over seeds. raw_hit10 shows
before vs adapted with dashed lines carrying the error-bar ends across to the neighbouring bar.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_adapt_11_2_many --root runs/crl/adapt_11_2_many
Writes <root>/plots/{raw_hit10,delta,adapted_minus_control}.png.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.goal_conditioned_rl.summarize_adapt_11_2_many import ARMS, KEYS, load_run  # noqa: E402

LABELS = {"baseline": "baseline\n(no context)", "ctx_critic": "h → critic", "ctx_actor_critic": "h → actor\n+ critic",
          "oracle_actor_critic": "oracle → actor\n+ critic", "all": "all arms\n(pooled)"}
GRAY, BLUE, ORANGE = "#9c9c9c", "#257de0", "#f47230"  # before (neutral reference), adapted, control
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
LINE = {GRAY: "#3d3d3d", BLUE: "#0f4a96", ORANGE: "#9a3a0a"}  # darker steps for the dashed error-bar bridges


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def bars(ax, groups, series, ylabel, title, zero_line=False, bridge=False):
    """series: [(label, color, {group: per-seed values})]. bridge: dashed lines from each error-bar end across to the
    neighbouring bar in the same group, to compare the std err ranges of adjacent bars."""
    n = len(series)
    w = 0.8 / n
    x = np.arange(len(groups))
    ends = []
    for i, (lab, col, vals) in enumerate(series):
        xs = x - 0.4 + w * (i + 0.5)
        m = [np.mean(vals[g]) for g in groups]
        se = [np.std(vals[g], ddof=1) / np.sqrt(len(vals[g])) for g in groups]
        ax.bar(xs, m, w * 0.9, color=col, label=lab, edgecolor="white", linewidth=1)
        ax.errorbar(xs, m, yerr=se, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
        ends.append((xs, np.array(m) - se, np.array(m) + se, LINE[col]))
    if bridge:
        for i in range(len(ends) - 1):
            (x0, lo0, hi0, c0), (x1, lo1, hi1, c1) = ends[i], ends[i + 1]
            for j in range(len(groups)):
                for y in (lo0[j], hi0[j]):
                    ax.plot([x0[j], x1[j]], [y, y], ls=(0, (3, 2)), lw=1, color=c0, zorder=4)
                for y in (lo1[j], hi1[j]):
                    ax.plot([x0[j], x1[j]], [y, y], ls=(0, (3, 2)), lw=1, color=c1, zorder=4)
    if zero_line:
        ax.axhline(0, color=INK2, lw=1)
    ax.set_xticks(x, [LABELS[g] for g in groups], color=INK)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    style(ax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_2_many")
    ap.add_argument("--note", default="", help="text appended to the figure titles (e.g. target count)")
    a = ap.parse_args()
    root = Path(a.root)
    runs = {}
    for arm in ARMS:
        for d in sorted(root.glob(f"{arm}_s[0-9]")):
            r = load_run(d)
            if r:
                runs[(arm, int(d.name[-1]))] = r
    seed = {k: {m: float(np.mean([t[m] for t in v.values()])) for m in KEYS} for k, v in runs.items()}
    groups = [g for g in ARMS if any(k[0] == g for k in runs)]
    members = {g: [k for k in runs if g == "all" or k[0] == g] for g in groups}
    per = lambda f: {g: [f(seed[k]) for k in members[g]] for g in groups}  # noqa: E731
    sub = f" — {a.note}" if a.note else ""
    foot = ("Bars: mean over seeds (n = 3, each seed averaged over targets); error bars: ± std err over seeds.")
    out = root / "plots"
    out.mkdir(exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, side, name in zip(axes, "LR", ("LEFT goals (adapted on)", "RIGHT goals (held out)")):
        bars(ax, groups, [("before", GRAY, per(lambda s: s["b" + side])),
                          ("adapted (append_target)", BLUE, per(lambda s: s["a" + side]))],
             "hit10 (%)", f"Raw hit10, {name}{sub}", bridge=True)
        ax.set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.text(0.01, 0.005, foot + " Dashed lines carry each bar's ± std err ends across to its neighbour.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "raw_hit10.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, side, name in zip(axes, "LR", ("LEFT goals (adapted on)", "RIGHT goals (held out)")):
        bars(ax, groups, [("adapted: after − before", BLUE, per(lambda s: s["a" + side] - s["b" + side])),
                          ("control: after − before", ORANGE, per(lambda s: s["c" + side] - s["b" + side]))],
             "Δ hit10 (points)", f"Δ = after − before, {name}{sub}", zero_line=True)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.text(0.01, 0.005, foot, fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "delta.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    bars(ax, groups, [("LEFT (adapted on)", BLUE, per(lambda s: s["aL"] - s["cL"])),
                      ("RIGHT (held out)", ORANGE, per(lambda s: s["aR"] - s["cR"]))],
         "adapted − control (hit10 points)", f"Adapted − matched control{sub}", zero_line=True)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.text(0.01, 0.005, foot, fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / "adapted_minus_control.png", dpi=140)
    plt.close(fig)
    print(f"wrote {out}/raw_hit10.png, delta.png, adapted_minus_control.png")


if __name__ == "__main__":
    main()
