"""Sim2sim environment-parameter ranges: Box A, its ID / OOD partition, the 15 adaptation targets, and what S2 changes.

Left: one row per physics parameter on the box coordinate u in [-1, 1] (Box A lo -> -1, hi -> +1), real values at the
ends. ID = central 60 % (|u| <= 0.6 on every parameter, pretraining samples here); OOD = outer 20 % bands at each end.
Markers: the 5 targets of each setting (S1-ID, S1-OOD, S2). Right: the clean vs noisy sim (S2 = ID physics, noisy sim).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_s2s_param_ranges
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

INK, INK2 = "#1f1f1f", "#6b6b6b"
BOX, IDC, OODC = "#e6e6e6", "#cfe2fb", "#fde0cf"
TGT = {"s1_id": ("S1-ID targets (clean sim)", "#257de0", "o", -0.22),
       "s1_ood": ("S1-OOD targets (clean sim; k = 1, 1, 3, 3, 10 params in an edge band)", "#f47230", "^", 0.0),
       "s2": ("S2 targets (noisy sim)", "#7a4fc9", "D", 0.22)}
NAMES = {"paddle_density": "paddle density", "puck_damping": "puck damping", "gravity": "gravity",
         "side_wall_restitution": "side-wall restitution", "end_wall_restitution": "end-wall restitution",
         "puck_restitution": "paddle–puck restitution", "pid_kp": "PID kp", "pid_ki": "PID ki",
         "paddle_damping": "paddle damping", "puck_density": "puck density"}


def fmt(v):
    return f"{v:.0f}" if abs(v) >= 100 else f"{v:.3g}"


def main():
    d = json.loads(Path("configs/crl/sim2sim/targets.json").read_text())
    box, core = d["box_a"], d["core"]
    params = list(box)
    u = lambda p, v: 2 * (v - box[p][0]) / (box[p][1] - box[p][0]) - 1  # noqa: E731

    fig = plt.figure(figsize=(13, 5.6))
    ax = fig.add_axes([0.17, 0.2, 0.47, 0.68])
    n = len(params)
    for i, p in enumerate(params):
        y = n - 1 - i
        ax.barh(y, 2, left=-1, height=0.62, color=OODC, edgecolor="white", lw=0)
        ax.barh(y, 2 * core, left=-core, height=0.62, color=IDC, edgecolor="white", lw=0)
        lo, hi = box[p]
        ax.text(-1.04, y, fmt(lo), ha="right", va="center", fontsize=8, color=INK2)
        ax.text(1.04, y, fmt(hi), ha="left", va="center", fontsize=8, color=INK2)
        for st, (_, col, mk, dy) in TGT.items():
            xs = [u(p, t[p]) for t in d["settings"][st]["targets"].values()]
            ax.scatter(xs, [y + dy] * len(xs), s=26, marker=mk, color=col, edgecolor="white", lw=0.6, zorder=3)
    ax.set_yticks(range(n), [NAMES[p] for p in reversed(params)], fontsize=9, color=INK)
    ax.set_xlim(-1.22, 1.22)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([-1, -core, 0, core, 1], ["Box A\nlow", "−0.6", "0\n(box centre)", "+0.6", "Box A\nhigh"], fontsize=8)
    for x in (-core, core):
        ax.axvline(x, color=INK2, lw=0.8, ls=":", zorder=1)
    ax.set_xlabel("position in Box A, u (each parameter scaled to [−1, 1]; numbers = real range ends)", fontsize=8.5,
                  color=INK2)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Physics parameters: Box A = ID (centre 60 %) + OOD (outer 20 % bands)", fontsize=10.5,
                 color=INK, loc="left")

    hand = [Patch(color=IDC, label="ID: |u| ≤ 0.6 on every param (pretraining DR samples here)"),
            Patch(color=OODC, label="OOD band: 0.6 < |u| ≤ 1 (never trained on)")] + [
        Line2D([], [], ls="none", marker=mk, color=col, markeredgecolor="white", ms=7, label=lab)
        for lab, col, mk, _ in TGT.values()]
    fig.legend(handles=hand, loc="lower left", bbox_to_anchor=(0.01, 0.0), ncol=3, frameon=False, fontsize=8)

    # right: the sims
    rx = fig.add_axes([0.68, 0.2, 0.31, 0.68])
    rx.axis("off")
    rx.set_title("What S2 changes: same ID physics, noisier sim", fontsize=10.5, color=INK, loc="left")
    rows = [("setting", "physics", "sim"), ("S1-ID", "ID (held-out points)", "clean"),
            ("S1-OOD", "OOD (edge bands)", "clean"), ("S2", "ID (held-out points)", "noisy")]
    for r, row in enumerate(rows):
        yy = 0.93 - r * 0.075
        for c, (txt, x) in enumerate(zip(row, (0.0, 0.25, 0.75))):
            col = INK if r == 0 else (TGT[["s1_id", "s1_ood", "s2"][r - 1]][1] if c == 0 else INK)
            rx.text(x, yy, txt, fontsize=9, color=col, fontweight="bold" if r == 0 or c == 0 else None,
                    transform=rx.transAxes, va="center")
    rx.plot([0, 1], [0.895, 0.895], color=INK2, lw=0.6, transform=rx.transAxes)
    sims = d["sims"]
    rows2 = [("sim switch", "clean", "noisy (S2)"),
             ("action smoothing (hist_len)", str(sims["clean"]["sim_overrides"]["hist_len"]),
              str(sims["noisy"]["sim_overrides"]["hist_len"])),
             ("action latency (control steps)", str(sims["clean"]["action_latency"]),
              str(sims["noisy"]["action_latency"])),
             ("puck observation noise", "off" if not sims["clean"]["sim_overrides"]["puck_noise"] else "on",
              "on" if sims["noisy"]["sim_overrides"]["puck_noise"] else "off")]
    for r, row in enumerate(rows2):
        yy = 0.55 - r * 0.075
        for c, (txt, x) in enumerate(zip(row, (0.0, 0.62, 0.8))):
            rx.text(x, yy, txt, fontsize=9, color=TGT["s2"][1] if (c == 2 and r > 0) else INK,
                    fontweight="bold" if r == 0 else None, transform=rx.transAxes, va="center")
    rx.plot([0, 1], [0.515, 0.515], color=INK2, lw=0.6, transform=rx.transAxes)
    rx.text(0.0, 0.17, "Pretraining, S1-ID and S1-OOD all use the clean sim.\n"
            "S2 targets are ID physics points (in distribution for the\n"
            "parameters); only the sim switches change, toward the real\n"
            "robot (smoother, delayed paddle; noisy puck observations).\n"
            "The oracle's input (the 10 parameters) does not include them.",
            fontsize=8.3, color=INK2, transform=rx.transAxes, va="center")
    fig.suptitle("Sim2sim environments: parameter ranges and adaptation targets", x=0.01, y=0.985, ha="left",
                 fontsize=12.5, color=INK)
    out = Path("runs/crl/s2s/plots/param_ranges_boxa_id_ood_s2.png")
    fig.savefig(out, dpi=150)
    print(out.resolve())


if __name__ == "__main__":
    main()
