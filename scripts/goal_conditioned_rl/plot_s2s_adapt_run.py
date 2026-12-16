"""One arm / seed of the sim2sim adaptation, all its training curves on one figure (one line per target + mean).

Panels: target LEFT (train) / RIGHT (test) / source hit10, min distance; critic / actor loss, Q, logsumexp, entropy,
alpha, skipped updates; collection hit10 and episode length; share of target rows in the replay (= in each batch:
append_target samples uniformly from the 1M FIFO that starts full of warm source rows); encoder losses (h arms).
Dashed gray = the pretraining run's last logged round (same learner, train envs), for scale.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_s2s_adapt_run --setting s2 --arm ctx_actor_critic --seed 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.goal_conditioned_rl.adapt_jg0_dr import left_right  # noqa: E402
from scripts.goal_conditioned_rl.plot_adapt_11_2_many import INK, INK2, style  # noqa: E402
from scripts.goal_conditioned_rl.plot_s2s_source_vs_target import side_hit10  # noqa: E402
from scripts.goal_conditioned_rl.train_jg0 import lattice_goals  # noqa: E402

TCOL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]  # one per target (categorical order)
NW = 1_000_000  # replay capacity


def load(d):
    L = [json.loads(x) for x in (d / "adapt.log").read_text().splitlines() if x.strip()]
    ch = [r for r in L if "chunk" in r]
    ev = [(0 if r.get("tag") == "before" else r["transitions"], r) for r in L if "left_hit10" in r]
    return ch, ev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/s2s")
    ap.add_argument("--setting", default="s2")
    ap.add_argument("--arm", default="ctx_actor_critic")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    root = Path(a.root)
    runs = {}
    for i in range(5):
        d = root / "adapt" / a.setting / f"{a.arm}_s{a.seed}_{a.setting}_{i}"
        if (d / "adapt.log").exists():
            runs[f"{a.setting}_{i}"] = load(d)
    pre = [json.loads(x) for x in (root / "pretrain" / f"{a.arm}_s{a.seed}" / "train.log").read_text().splitlines()
           if x.strip()]
    pre_last = [r for r in pre if "round" in r and "critic_loss" in r][-1]
    left, right = left_right(lattice_goals(5, 7))
    spec = {}
    for t in runs:
        f = root / "specialists" / f"{t}_s0" / "final_eval.json"
        if f.exists():
            spec[t] = side_hit10(json.loads(f.read_text())["best"]["detail"]["test_id"], left, right)
    enc = any("enc_loss" in r for ch, _ in runs.values() for r in ch)

    panels = [
        ("eval", "left_hit10", "target LEFT hit10 % (train goals)", 100, "L"),
        ("eval", "right_hit10", "target RIGHT hit10 % (held-out goals)", 100, "R"),
        ("eval", "source_hit10", "source val_id hit10 % (forgetting)", 100, None),
        ("eval", "left_min_dist", "target LEFT mean min distance (m)", 1, None),
        ("chunk", "critic_loss", "critic loss", 1, None),
        ("chunk", "actor_loss", "actor loss", 1, None),
        ("chunk", "q", "Q = critic score of the actor's action", 1, None),
        ("chunk", "logsumexp", "critic logsumexp", 1, None),
        ("chunk", "entropy", "policy entropy", 1, None),
        ("chunk", "alpha", "entropy coefficient alpha", 1, None),
        ("chunk", "collect_hit10", "collection hit10 % (target, LEFT goals)", 100, None),
        ("chunk", "ep_len", "collection episode length (steps)", 1, None),
        ("share", None, "target share of replay = of each batch (%)", 100, None),
        ("chunk", "skipped_update", "skipped updates (non-finite grads)", 1, None),
    ]
    if enc:
        panels += [("chunk", "enc_loss", "encoder loss", 1, None),
                   ("encmse", None, "encoder prediction MSE: own h vs shuffled h", 1, None)]
    nc = 4
    nr = int(np.ceil(len(panels) / nc))
    fig, axes = plt.subplots(nr, nc, figsize=(4.4 * nc, 3.0 * nr))
    axes = axes.ravel()
    for ax, (kind, key, title, sc, side) in zip(axes, panels):
        allv = []
        for (t, (ch, ev)), col in zip(runs.items(), TCOL):
            if kind == "eval":
                x = [s for s, _ in ev]
                y = [sc * r[key] for _, r in ev]
                ax.plot(x, y, color=col, lw=1.3, marker="o", ms=3, label=t)
            elif kind == "share":
                x = [r["transitions"] for r in ch]
                y = [sc * min(r["transitions"], NW) / NW for r in ch]
                ax.plot(x, y, color=INK, lw=1.8)
                continue
            elif kind == "encmse":
                x = [r["transitions"] for r in ch]
                ax.plot(x, [r["enc_mse"] for r in ch], color=col, lw=1.2)
                ax.plot(x, [r["enc_mse_shuffled_h"] for r in ch], color=col, lw=1.2, ls="--")
                continue
            else:
                x = [r["transitions"] for r in ch]
                y = [sc * r[key] for r in ch]
                ax.plot(x, y, color=col, lw=1.2, label=t)
            allv.append((x, y))
        if kind in ("eval", "chunk") and allv and len({len(v[0]) for v in allv}) == 1:
            ax.plot(allv[0][0], np.mean([v[1] for v in allv], 0), color=INK, lw=2.4, label="mean")
        if side and spec:
            c = float(np.mean([s[side] for s in spec.values()]))
            ax.axhline(c, color="#7a4fc9", ls="--", lw=1.2)
            ax.text(0.99, c, f"specialist ceiling {c:.0f}", color="#7a4fc9", fontsize=7.5, ha="right", va="bottom",
                    transform=ax.get_yaxis_transform())
        if kind == "chunk" and key in pre_last and key != "skipped_update":
            v = sc * pre_last[key]
            ax.axhline(v, color=INK2, ls=":", lw=1.3)
            ax.text(0.01, v, "end of pretraining", color=INK2, fontsize=7.5, va="bottom",
                    transform=ax.get_yaxis_transform())
        if kind == "encmse":
            ax.text(0.98, 0.95, "solid = own h, dashed = shuffled h", fontsize=7.5, ha="right", va="top",
                    color=INK2, transform=ax.transAxes)
        ax.set_title(title, fontsize=9.5, color=INK)
        ax.set_xlabel("target steps", fontsize=8)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(3, 3))
        style(ax)
    for ax in axes[len(panels):]:
        ax.axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"{a.setting.upper()} adaptation, {a.arm} seed {a.seed}: append_target, 200k target steps, "
                 f"20k updates (UTD 0.1), lr 3e-4", y=1.0, fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = root / "plots" / f"adapt_run_{a.setting}_{a.arm}_s{a.seed}.png"
    fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main()
