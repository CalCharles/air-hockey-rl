"""Source-sim reference vs target for the many-target 11.2 run.

source  = the pretrained policy (no adaptation) on 34 environments that run actually trained on (rounds 1..best round
          of its pretraining; make_11_2_train_envs.py), eval as in the many-target run (15 LEFT + 15 RIGHT goals x 10
          launches, same seeds).
target  = the same policy on the many-target targets (before), and after append_target (adapted), from
          runs/crl/adapt_11_2_many; only targets finished in every run (or --n-targets).
Per run: mean over its environments; per arm: mean ± std err over the 3 seeds; differences paired by seed with a
t 95 % interval. Writes <out>/summary.md and <out>/plots/source_vs_target.png.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_11_2_source
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.goal_conditioned_rl.plot_adapt_11_2_many import BLUE, GRAY, LINE, bars  # noqa: E402
from scripts.goal_conditioned_rl.summarize_adapt_11_2_many import ARMS, NAMES, ci, load_run, ms  # noqa: E402

GREEN = "#008a17"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="runs/crl/adapt_11_2_many/source_train_envs")
    ap.add_argument("--many", default="runs/crl/adapt_11_2_many")
    ap.add_argument("--n-targets", type=int, default=0, help="0 = targets finished in every run")
    a = ap.parse_args()
    src, many = Path(a.src), Path(a.many)
    LINE.setdefault(GREEN, "#005c0f")

    source, check, target = {}, {}, {}
    for arm in ARMS:
        for s in range(3):
            n = f"{arm}_s{s}"
            f = src / n / "results.json"
            if not f.exists():
                continue
            r = json.loads(f.read_text())
            tr = [v["before"] for k, v in r.items() if k.startswith("train_") and "before" in v]
            if tr:
                source[(arm, s)] = dict(L=100 * np.mean([b["left_hit10"] for b in tr]),
                                        R=100 * np.mean([b["right_hit10"] for b in tr]), n=len(tr))
            if "before" in r.get("check_id000", {}):
                check[(arm, s)] = r["check_id000"]["before"]
            target[(arm, s)] = load_run(many / n)
    keys = sorted(set(source) & set(target))
    common = sorted(set.intersection(*[set(target[k]) for k in keys]))
    if a.n_targets:
        common = common[:a.n_targets]
    tgt = {k: {m: float(np.mean([target[k][t][m] for t in common])) for m in ("bL", "bR", "aL", "aR")} for k in keys}
    groups = {arm: [k for k in keys if k[0] == arm] for arm in ARMS}
    groups = {g: ks for g, ks in groups.items() if ks}

    out = ["# Source-sim reference vs target (spec 11.2, many-target run)", "",
           f"hit10 %, LEFT = 15 adapted goals, RIGHT = 15 held-out goals, 10 launches. **Source**: each run's "
           f"pretrained policy on {source[keys[0]]['n']} environments it trained on. **Target before / adapted**: the "
           f"same policy on {len(common)} new box-A targets ({common[0]}–{common[-1]}), before and after "
           f"append_target. Per run: mean over environments; mean ± std err over 3 seeds.", "",
           "## 1. hit10 (%)", "",
           "| arm | source: left / right | target before: left / right | target adapted: left / right |",
           "|---|---|---|---|"]
    for g, ks in groups.items():
        c = lambda f: ms([f(k) for k in ks])  # noqa: E731
        out.append(f"| {NAMES[g]} | {c(lambda k: source[k]['L'])} / {c(lambda k: source[k]['R'])} | "
                   f"{c(lambda k: tgt[k]['bL'])} / {c(lambda k: tgt[k]['bR'])} | "
                   f"{c(lambda k: tgt[k]['aL'])} / {c(lambda k: tgt[k]['aR'])} |")
    out += ["", "## 2. Gap to source (target − source, hit10 points; paired by seed, t 95 % CI over seeds)", "",
            "| arm | before − source: left | right | adapted − source: left | right |", "|---|---|---|---|---|"]
    for g, ks in groups.items():
        cells = []
        for m, side in (("bL", "L"), ("bR", "R"), ("aL", "L"), ("aR", "R")):
            x = [tgt[k][m] - source[k][side] for k in ks]
            cells.append(f"{ms(x)} {ci(x)}")
        out.append(f"| {NAMES[g]} | " + " | ".join(cells) + " |")
    if check:
        out += ["", "## Reproducibility check (target id000 re-evaluated here vs the many-target run's before)", "",
                "| run | left: here / before | right: here / before |", "|---|---|---|"]
        for k in sorted(check):
            b = json.loads((many / f"{k[0]}_s{k[1]}" / "results.json").read_text())["id000"]["before"]
            out.append(f"| {k[0]}_s{k[1]} | {100 * check[k]['left_hit10']:.1f} / {100 * b['left_hit10']:.1f} | "
                       f"{100 * check[k]['right_hit10']:.1f} / {100 * b['right_hit10']:.1f} |")
    text = "\n".join(out) + "\n"
    (src / "summary.md").write_text(text)
    print(text)

    arms = list(groups)
    per = lambda f: {g: [f(k) for k in groups[g]] for g in arms}  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    for ax, side, name in zip(axes, "LR", ("LEFT goals (adapted on)", "RIGHT goals (held out)")):
        bars(ax, arms, [("source (trained envs)", GREEN, per(lambda k: source[k][side])),
                        ("target before", GRAY, per(lambda k: tgt[k]["b" + side])),
                        ("target adapted", BLUE, per(lambda k: tgt[k]["a" + side]))],
             "hit10 (%)", f"hit10, {name}", bridge=True)
        ax.set_ylim(0, 100)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.text(0.01, 0.005, "Bars: mean over seeds (n = 3, each seed averaged over its environments); error bars: ± std "
             "err over seeds. Dashed lines carry each bar's ± std err ends across to its neighbour.", fontsize=8,
             color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    (src / "plots").mkdir(exist_ok=True)
    fig.savefig(src / "plots" / "source_vs_target.png", dpi=140)
    print(f"wrote {src}/plots/source_vs_target.png")


if __name__ == "__main__":
    main()
