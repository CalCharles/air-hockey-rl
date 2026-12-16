"""Sim2sim adaptation: training losses vs target steps per arm, one row per setting.

Columns: critic loss, actor loss, and (h arms only) the dynamics encoder's loss: next-state prediction MSE on
held-out query rows of an instance, given the h encoded from that same instance's context (kl_coef 0).
Values are the per-chunk logged means (500 updates per 5k target steps). Per seed: mean over its 5 targets; per arm:
mean ± s.e. over seeds. Hollow marker at "end of pretraining" = the pretraining run's last logged round (same seed).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_s2s_adapt_losses [--settings s1_id s1_ood s2]
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.goal_conditioned_rl.plot_adapt_11_2_many import INK, INK2, style  # noqa: E402
from scripts.goal_conditioned_rl.plot_s2s_adapt_curves import ARMS, MARK  # noqa: E402
from scripts.goal_conditioned_rl.plot_s2s_source_vs_target import SETTINGS  # noqa: E402

KEYS = ["critic_loss", "actor_loss", "enc_mse"]
X0 = 2000  # where "end of pretraining" sits on the log axis


def load(root, setting, adapt_dir="adapt"):
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # (arm, seed) -> step -> [key values]
    for d in sorted((root / adapt_dir / setting).glob("*_s*_*")):
        f = d / "adapt.log"
        if not f.exists():
            continue
        L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        if not any("all_done" in r for r in L):
            continue
        arm = next(a for a in ARMS if d.name.startswith(a + "_s"))
        seed = int(d.name[len(arm) + 2:].split("_")[0])
        for r in L:
            if "chunk" in r:
                per[(arm, seed)][r["transitions"]].append([r.get(k, np.nan) for k in KEYS])
    return per


def pre_end(root, arm, seed):
    f = root / "pretrain" / f"{arm}_s{seed}" / "train.log"
    L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
    r = [r for r in L if "round" in r and "critic_loss" in r][-1]
    return [r.get(k, np.nan) for k in KEYS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/s2s")
    ap.add_argument("--settings", nargs="+", default=["s1_id", "s1_ood", "s2"])
    ap.add_argument("--adapt-dir", default="adapt", help="e.g. adapt_2m for the 2M-step S1-ID runs")
    ap.add_argument("--budget", type=int, default=200000, help="target steps of the runs (sets axis)")
    a = ap.parse_args()
    root = Path(a.root)
    fig, axes = plt.subplots(len(a.settings), 3, figsize=(15, 4.3 * len(a.settings)), squeeze=False)
    B = a.budget
    bl = f"{B // 1000}k" if B < 1_000_000 else f"{B / 1e6:g}M"
    md = ["# Adaptation losses, mean ± s.e. over seeds (per seed: mean over its targets)", ""]
    titles = ["critic loss", "actor loss", "dynamics encoder loss (next-state MSE, h arms)"]
    for row, st in zip(axes, a.settings):
        per = load(root, st, a.adapt_dir)
        md += [f"## {SETTINGS[st]}", "", "| arm | " + " | ".join(f"{k} pretrain end → 5k → {bl}" for k in KEYS) + " |",
               "|---|" + "---|" * len(KEYS)]
        for arm, (lab, col) in ARMS.items():
            seeds = sorted(s for (ar, s) in per if ar == arm)
            if not seeds:
                continue
            steps = sorted(per[(arm, seeds[0])])
            M = np.array([[np.mean(per[(arm, s)][t], 0) for t in steps] for s in seeds])  # seeds × steps × keys
            P = np.array([pre_end(root, arm, s) for s in seeds])                         # seeds × keys
            mu, se = M.mean(0), M.std(0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else 0 * M[0]
            pmu = P.mean(0)
            cells = []
            for ki, k in enumerate(KEYS):
                cells.append("–" if np.isnan(mu[0, ki]) else f"{pmu[ki]:.3f} → {mu[0, ki]:.3f} → {mu[-1, ki]:.3f}")
            md.append(f"| {lab} | " + " | ".join(cells) + " |")
            for ci, kis in enumerate([[0], [1], [2]]):
                ax = row[ci]
                for ki in kis:
                    if np.isnan(mu[0, ki]):
                        continue
                    ax.plot(steps, mu[:, ki], color=col, lw=2.0, marker=MARK[arm], ms=4, markevery=4 if B <= 200000 else 0.06,
                            label=f"{lab} (n = {len(seeds)})")
                    ax.fill_between(steps, mu[:, ki] - se[:, ki], mu[:, ki] + se[:, ki], color=col, alpha=0.15, lw=0)
                    ax.plot([X0], [pmu[ki]], marker=MARK[arm], ms=7, mfc="white", mec=col, mew=1.6, ls="none")
                    ax.plot([X0, steps[0]], [pmu[ki], mu[0, ki]], color=col, lw=1.0, ls=":")
        md.append("")
        for ci, ax in enumerate(row):
            ax.set_xscale("log")
            if B > 200000:
                ax.set_xticks([X0, 1e4, 2e4, 1e5, 2e5, 5e5, 1e6, 2e6])
                ax.set_xticklabels(["end of\npretrain", "10k", "20k", "100k", "200k", "500k", "1M", "2M"])
            else:
                ax.set_xticks([X0, 5000, 10000, 20000, 50000, 100000, 200000])
                ax.set_xticklabels(["end of\npretrain", "5k", "10k", "20k", "50k", "100k", "200k"])
            ax.set_xlim(X0 * 0.8, 1.5 * B)
            ax.set_title(f"{SETTINGS[st].split(' (')[0]}: {titles[ci]}", fontsize=10.5, color=INK)
            ax.set_xlabel("target steps (log)")
            style(ax)
        row[0].set_ylabel("loss")
        row[2].set_ylabel("MSE")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.975))
    fig.suptitle(f"Adaptation losses (append_target, {bl} target steps, 500 updates per 5k steps): mean ± s.e. over "
                 "seeds; hollow marker = end of pretraining", y=0.995, fontsize=13, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = root / "plots" / (f"adapt_losses_{'_'.join(a.settings)}" + ("" if a.adapt_dir == "adapt" else f"_{a.adapt_dir}"))
    fig.savefig(out.with_suffix(".png"), dpi=130)
    out.with_suffix(".md").write_text("\n".join(md))
    print(out.with_suffix(".png"))


if __name__ == "__main__":
    main()
