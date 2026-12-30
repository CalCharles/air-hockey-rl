"""Plot frozen CRL and its 5k observation forecast from the saved S2 run table."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TARGETS = [f"s2_{i}" for i in range(5)] + [f"new_{i}" for i in range(5)] + ["proxy"]


def scores(path):
    """Keep only the unchanged baseline and the pre-search checkpoint."""
    cells = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            target, arm, seed = r["target"], r["arm"], int(r["seed"])
            if arm not in ("frozen", "forecast/before"):
                continue
            key = (target, arm, seed)
            if key in cells or int(r["budget"]) != (0 if arm == "frozen" else 5000):
                raise ValueError(f"Unexpected record for {key}")
            cells[key] = float(r["score"])
    if len(cells) != 4 * len(TARGETS):
        raise ValueError("Expected one frozen and three forecast rows per simulator")
    for t in TARGETS:
        fits = [cells[t, "forecast/before", s] for s in range(3)]
        yield t, cells[t, "frozen", 0], mean(fits), stdev(fits)


def plot(source, output):
    ink, slate, line = "#152F47", "#50687B", "#D7E3EB"
    teal, orange = "#00786E", "#BA501F"
    fig = plt.figure(figsize=(11.6, 7.35))
    ax = fig.add_axes([0.17, 0.14, 0.49, 0.64])
    fig.text(
        0.044,
        0.922,
        "Two-step forecasts improved juggling in 10 of 11 simulators",
        weight="bold",
        size=17.5,
        color=ink,
    )
    fig.text(
        0.044,
        0.865,
        "Mean steps with the puck on the far half of the table per 250-step launch",
        color=slate,
        size=12,
    )
    ax.set_xlim(12, 54)
    ax.set_xticks(range(15, 51, 5))
    ax.set_ylim(11.7, -0.55)
    ax.set_yticks([])
    ax.tick_params(length=0, pad=6, colors=slate, labelsize=10)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", linewidth=0.7, color=line)
    labels = [
        Line2D(
            [],
            [],
            marker="o",
            ls="",
            markeredgecolor=slate,
            markeredgewidth=1.6,
            markerfacecolor="white",
            markersize=7,
            label="Frozen CRL",
        ),
        Line2D([], [], marker="D", ls="", color=teal, markersize=6, label="With forecast"),
    ]
    fig.legend(
        handles=labels,
        frameon=False,
        ncol=2,
        loc="center left",
        bbox_to_anchor=(0.16, 0.812),
        labelcolor=ink,
        fontsize=10.5,
        handletextpad=0.2,
        columnspacing=1.3,
    )
    cols = (0.75, 0.85, 0.955)
    for x, name in zip(cols, ("Frozen", "Forecast", "Change"), strict=True):
        fig.text(x, 0.812, name, color=slate, weight="bold", size=10.5, ha="right", va="center")
    fig.text(0.044, 0.812, "Simulator", color=slate, weight="bold", size=10.5, va="center")
    for i, (target, baseline, forecast, sd) in enumerate(scores(source)):
        y = i + 0.55 * (i // 5)
        height = 0.14 + 0.64 * (11.7 - y) / 12.25
        if i in (5, 10):
            fig.add_artist(Line2D([0.044, 0.955], [height + 0.041] * 2, color=line, lw=1))
        change = forecast - baseline
        color = teal if change > 0 else orange
        label = "Calibrated" if target == "proxy" else target
        fig.text(0.044, height, label, color=ink, size=11.5, va="center")
        ax.plot([baseline, forecast], [y, y], color=color, alpha=0.48, lw=3)
        ax.plot(baseline, y, "o", color="white", mec=slate, mew=1.6, ms=7)
        ax.errorbar(forecast, y, xerr=sd, fmt="D", markersize=5.8, color=color, capsize=4, lw=1.4, zorder=4)
        for j, (x, v) in enumerate(zip(cols, (baseline, forecast, change), strict=True)):
            fig.text(
                x,
                height,
                f"{v:+.2f}" if j == 2 else f"{v:.2f}",
                color=color if j == 2 else ink,
                size=11.5,
                va="center",
                ha="right",
                weight="bold" if j == 2 else "normal",
            )
    fig.text(
        0.044,
        0.042,
        "Each fit used 5,000 target steps. Whiskers show ±1 SD over three fits per "
        "simulator. All policies used the center goal.",
        size=10,
        color=slate,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.runs, args.output)
