"""Sim2sim adaptation curves: hit10 vs target steps per arm, LEFT (train) / RIGHT (test) / source (forgetting).

Reads runs/crl/s2s/adapt/<setting>/<arm>_s<seed>_<target>/adapt.log (finished runs only). Per seed: mean over its
finished targets; per arm: mean ± s.e. over seeds. "before" (0 target steps) is drawn at 2k on the log axis.
Specialist ceiling (dashed) on the LEFT / RIGHT panels: mean over the setting's 5 specialists (best checkpoint).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_s2s_adapt_curves [--settings s2 s1_ood s1_id]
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

from scripts.goal_conditioned_rl.adapt_jg0_dr import left_right  # noqa: E402
from scripts.goal_conditioned_rl.plot_adapt_11_2_many import INK, INK2, style  # noqa: E402
from scripts.goal_conditioned_rl.plot_s2s_source_vs_target import SETTINGS, side_hit10  # noqa: E402
from scripts.goal_conditioned_rl.train_jg0 import lattice_goals  # noqa: E402

ARMS = {"baseline": ("baseline (no context)", "#257de0"), "ctx_critic": ("h → critic", "#f47230"),
        "ctx_actor_critic": ("h → actor + critic", "#00b894"),
        "oracle_actor_critic": ("oracle → actor + critic", "#f2a600")}
MARK = {"baseline": "o", "ctx_critic": "s", "ctx_actor_critic": "^", "oracle_actor_critic": "D"}
PANELS = [("left_hit10", "target, LEFT goals (adapted on)"), ("right_hit10", "target, RIGHT goals (held out)"),
          ("source_hit10", "source val_id (clean sim; forgetting)")]
X0 = 2000  # where "before" sits on the log axis


def load(root, setting, adapt_dir="adapt"):
    per = collections.defaultdict(lambda: collections.defaultdict(list))  # (arm, seed) -> step -> [run curves]
    n = 0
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
            if "left_hit10" in r:
                step = 0 if r.get("tag") == "before" else r["transitions"]
                per[(arm, seed)][step].append([100 * r[k] for k, _ in PANELS])
        n += 1
    return per, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/s2s")
    ap.add_argument("--settings", nargs="+", default=["s2", "s1_ood", "s1_id"])
    ap.add_argument("--adapt-dir", default="adapt", help="e.g. adapt_2m for the 2M-step S1-ID runs")
    ap.add_argument("--no-source", action="store_true", help="target LEFT / RIGHT panels only (writes *_lr.png)")
    ap.add_argument("--vertical", action="store_true", help="stack each setting's panels vertically (writes *_vert.png)")
    ap.add_argument("--budget", type=int, default=200000, help="target steps of the runs (sets axis and table)")
    a = ap.parse_args()
    root = Path(a.root)
    left, right = left_right(lattice_goals(5, 7))
    data = {}
    for st in a.settings:
        per, n = load(root, st, a.adapt_dir)
        if n:
            data[st] = (per, n)
    out = root / "plots"
    out.mkdir(exist_ok=True)
    NP = 2 if a.no_source else 3
    if a.vertical:
        fig, axes = plt.subplots(len(data) * NP, 1, figsize=(7, 4.0 * NP * len(data)), squeeze=False)
        axes = axes.reshape(len(data), NP)
    else:
        fig, axes = plt.subplots(len(data), NP, figsize=(5 * NP, 4.3 * len(data)), squeeze=False)
    B = a.budget
    bl = f"{B // 1000}k" if B < 1_000_000 else f"{B / 1e6:g}M"
    mids = [t for t in (200000, 1000000) if t < B]  # extra table columns for long runs
    md = ["# Adaptation curves, hit10 %, mean ± s.e. over seeds (per seed: mean over its targets)", ""]
    for row, (st, (per, n)) in zip(axes, data.items()):
        spec = [side_hit10(json.loads((root / "specialists" / f"{st}_{i}_s0" / "final_eval.json").read_text())
                           ["best"]["detail"]["test_id"], left, right) for i in range(5)
                if (root / "specialists" / f"{st}_{i}_s0" / "final_eval.json").exists()]
        md += [f"## {SETTINGS[st]} ({n} runs)", "",
               "| arm | seeds | " + " | ".join(f"{p} before → " + " → ".join([f"{t // 1000}k" if t < 1_000_000 else f"{t / 1e6:g}M" for t in mids] + [bl])
                                     for p in ("LEFT", "RIGHT", "source")[:NP]) + " |",
               "|---|---|" + "---|" * NP]
        for arm, (lab, col) in ARMS.items():
            seeds = sorted(s for (ar, s) in per if ar == arm)
            if not seeds:
                continue
            steps = sorted(set.intersection(*(set(per[(arm, s)]) for s in seeds)))
            sm = np.array([[np.mean(per[(arm, s)][t], 0) for t in steps] for s in seeds])  # seed x step x panel
            m = sm.mean(0)
            se = sm.std(0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else np.zeros_like(m)
            x = [X0 if t == 0 else t for t in steps]
            for k, ax in enumerate(row):
                ax.fill_between(x, m[:, k] - se[:, k], m[:, k] + se[:, k], color=col, alpha=0.15, lw=0)
                ax.plot(x, m[:, k], color=col, lw=2, marker=MARK[arm], ms=5, label=f"{lab} (n = {len(seeds)} seeds)")
            if 0 in steps and B in steps:
                ii = [steps.index(t) for t in mids if t in steps]
                i0, i1 = steps.index(0), steps.index(B)
                md.append(f"| {lab} | {len(seeds)} | " + " | ".join(
                    f"{m[i0, k]:.1f} → " + "".join(f"{m[i, k]:.1f} → " for i in ii)
                    + f"{m[i1, k]:.1f} ± {se[i1, k]:.1f}" for k in range(NP)) + " |")
        for k, (ax, (_, title)) in enumerate(zip(row, PANELS[:NP])):
            if k < 2 and spec:
                c = float(np.mean([s["LR"[k]] for s in spec]))
                ax.axhline(c, color=INK2, ls="--", lw=1.2)
                ax.text(1.05 * B, c, f"specialist\nceiling {c:.0f}", color=INK2, fontsize=8, va="center")
            ax.set_xscale("log")
            if B > 200000:
                ax.set_xticks([X0, 1e4, 2e4, 1e5, 2e5, 5e5, 1e6, 2e6],
                              ["before", "10k", "20k", "100k", "200k", "500k", "1M", "2M"])
            else:
                ax.set_xticks([X0, 5e3, 1e4, 2e4, 5e4, 1e5, 2e5], ["before", "5k", "10k", "20k", "50k", "100k", "200k"])
            ax.minorticks_off()
            ax.set_xlim(1.6e3, 1.8 * B)
            ax.set_title(f"{SETTINGS[st].split(' (')[0]}: {title}", fontsize=10, color=INK)
            ax.set_xlabel("target steps (log)")
            if k == 0 or a.vertical:
                ax.set_ylabel("hit10 (%)")
            style(ax)
        if spec:
            md += ["", f"Specialist ceiling (best ckpt, {len(spec)} targets): LEFT "
                   f"{np.mean([s['L'] for s in spec]):.1f}, RIGHT {np.mean([s['R'] for s in spec]):.1f}"]
        md.append("")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4 if NP == 3 else 2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(f"Adaptation to the target (append_target, {bl} target steps): mean ± s.e. over seeds", y=1.03,
                 color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    tag = "_".join(data) + ("" if a.adapt_dir == "adapt" else f"_{a.adapt_dir}") + ("_lr" if a.no_source else "") + ("_vert" if a.vertical else "")
    fig.savefig(out / f"adapt_curves_{tag}.png", dpi=140, bbox_inches="tight")
    (out / f"adapt_curves_{tag}.md").write_text("\n".join(md))
    print(out / f"adapt_curves_{tag}.png")
    print("\n".join(md))


if __name__ == "__main__":
    main()
