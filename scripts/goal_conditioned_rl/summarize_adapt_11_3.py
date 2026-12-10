"""Spec 11.3 summary: residual-actor adaptation (critic existing / fresh) vs 11.2's full-network update.

Per run (arm, seed), over the targets finished in every 11.3 run:
  source       11.2's source reference (pretrained policy on 34 of its own training environments, lovelace)
  before       the pretrained policy on the target, re-measured in each 11.3 run (midi, A5500)
  residual     after 20k target steps on the LEFT goals with the base actor frozen and a residual actor trained;
               critic "existing" (11.3b) or "fresh" (11.3a)
  full update  11.2's append_target result on the same run and target (lovelace, full network trained)
Per arm: mean ± std err over seeds (each seed averaged over its targets); pooled over the 3 deployable arms.
Differences are paired by run, with a t 95 % interval over runs, and the number of targets (averaged over runs)
where the difference is positive.

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from scripts.goal_conditioned_rl.plot_adapt_11_2_many import BLUE, GRAY, LINE, ORANGE, bars  # noqa: E402
from scripts.goal_conditioned_rl.summarize_adapt_11_2_many import NAMES, ci, ms  # noqa: E402

ARMS = ("baseline", "ctx_critic", "ctx_actor_critic")
CRITICS = ("existing", "fresh")
GREEN, PURPLE = "#008a17", "#7b3fbf"
CNAME = {"existing": "residual, existing critic (11.3b)", "fresh": "residual, fresh critic (11.3a)"}


def load(path: Path):
    f = path / "results.json"
    return json.loads(f.read_text()) if f.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_3")
    ap.add_argument("--many", default="runs/crl/adapt_11_2_many")
    ap.add_argument("--src", default="runs/crl/adapt_11_2_many/source_train_envs")
    a = ap.parse_args()
    root, many, src = Path(a.root), Path(a.many), Path(a.src)
    LINE.setdefault(GREEN, "#005c0f")
    LINE.setdefault(PURPLE, "#4b2277")

    # per (critic, run): {target: dict}
    res = {}
    for c in CRITICS:
        for d in sorted((root / c).glob("*_s[0-9]")):
            r = load(d)
            res[(c, d.name)] = {t: v for t, v in r.items() if "before" in v and "append_target" in v.get("runs", {})}
    runs = sorted({n for _, n in res})
    targets = sorted(set.intersection(*[set(v) for v in res.values()])) if res else []
    keys = [(arm, s) for arm in ARMS for s in range(10) if f"{arm}_s{s}" in runs]
    P = lambda x: 100 * float(x)  # noqa: E731

    rows = {}  # (arm, s) -> metric -> value (mean over targets) ; plus per-target arrays
    pert = {}
    for arm, s in keys:
        n = f"{arm}_s{s}"
        full = load(many / n)
        srcr = load(src / n)
        tr = [v["before"] for k, v in srcr.items() if k.startswith("train_") and "before" in v]
        m = {}
        pt = {}
        for side, S in (("left", "L"), ("right", "R")):
            m["src" + S] = 100 * np.mean([b[f"{side}_hit10"] for b in tr]) if tr else np.nan
            for c in CRITICS:
                R = res.get((c, n), {})
                pt[f"b_{c}" + S] = np.array([P(R[t]["before"][f"{side}_hit10"]) for t in targets])
                pt[f"r_{c}" + S] = np.array([P(R[t]["runs"]["append_target"][-1][f"{side}_hit10"]) for t in targets])
            pt["f" + S] = np.array([P(full[t]["runs"]["append_target"][-1][f"{side}_hit10"]) for t in targets])
            pt["fb" + S] = np.array([P(full[t]["before"][f"{side}_hit10"]) for t in targets])
            pt["b" + S] = (pt["b_existing" + S] + pt["b_fresh" + S]) / 2  # identical policy; two measurements
        rows[(arm, s)] = {**m, **{k: float(v.mean()) for k, v in pt.items()}}
        pert[(arm, s)] = pt
    groups = {arm: [k for k in keys if k[0] == arm] for arm in ARMS}
    groups = {g: ks for g, ks in groups.items() if ks}
    groups_all = dict(groups, **{"pooled": keys})
    gname = lambda g: f"**deployable pooled ({len(keys)} runs)**" if g == "pooled" else NAMES[g]  # noqa: E731

    out = ["# Spec 11.3: residual-actor adaptation vs 11.2's full-network update", "",
           f"hit10 %, LEFT = 15 adapted goals, RIGHT = 15 held-out goals, 10 launches per goal. Targets: "
           f"{len(targets)} ({targets[0]}–{targets[-1]}) of 11.2's 50 in-distribution targets. Runs: {len(keys)} "
           f"({', '.join(f'{a}_s{s}' for a, s in keys)}). Per run: mean over targets; mean ± std err over seeds; "
           "pooled = the 3 deployable arms together.", "",
           "Source = 11.2's reference on 34 training environments (lovelace). Before / residual = measured in the 11.3 "
           "runs (midi A5500); before is the mean of the two identical-policy measurements (existing and fresh "
           "run). Full update = 11.2's append_target on the same run and target (lovelace).", "",
           "## 1. Raw hit10 (%)", "",
           "| arm | source: L / R | before: L / R | residual existing: L / R | residual fresh: L / R | "
           "11.2 full update: L / R |", "|---|---|---|---|---|---|"]
    for g, ks in groups_all.items():
        c = lambda f: ms([rows[k][f] for k in ks])  # noqa: E731
        out.append(f"| {gname(g)} | {c('srcL')} / {c('srcR')} | {c('bL')} / {c('bR')} | {c('r_existingL')} / "
                   f"{c('r_existingR')} | {c('r_freshL')} / {c('r_freshR')} | {c('fL')} / {c('fR')} |")

    def diff_table(title, pairs):
        nonlocal out
        out += ["", title, "",
                "| arm | comparison | LEFT: mean ± se | LEFT 95 % CI | runs > 0 | targets > 0 | RIGHT: mean ± se | "
                "RIGHT 95 % CI | runs > 0 | targets > 0 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for g, ks in groups_all.items():
            for lab, x_, y_ in pairs:
                cells = []
                for S in "LR":
                    d = [rows[k][x_ + S] - rows[k][y_ + S] for k in ks]
                    tcell = "-"  # source has no per-target values (different environments)
                    if y_ + S in pert[ks[0]]:
                        dt = np.mean([pert[k][x_ + S] - pert[k][y_ + S] for k in ks], axis=0)
                        tcell = f"{int((dt > 0).sum())} / {len(dt)}"
                    cells += [ms(d), ci(d), f"{sum(v > 0 for v in d)} / {len(d)}", tcell]
                out.append(f"| {gname(g)} | {lab} | " + " | ".join(cells) + " |")

    diff_table("## 2. Δ = adapted − before (hit10 points; residual vs its own before on midi, full update vs 11.2's "
               "before on lovelace)",
               [("residual existing − before", "r_existing", "b_existing"),
                ("residual fresh − before", "r_fresh", "b_fresh"),
                ("11.2 full update − 11.2 before", "f", "fb")])
    diff_table("## 3. Residual − 11.2 full update (after adaptation, hit10 points)",
               [("residual existing − full", "r_existing", "f"), ("residual fresh − full", "r_fresh", "f")])
    diff_table("## 4. Adapted − source (hit10 points)",
               [("residual existing − source", "r_existing", "src"), ("residual fresh − source", "r_fresh", "src"),
                ("before − source", "b", "src")])
    # before reproducibility across hardware
    bdiff = {S: [rows[k]["b" + S] - rows[k]["fb" + S] for k in keys] for S in "LR"}
    bsame = [rows[k]["b_existingL"] - rows[k]["b_freshL"] for k in keys]
    out += ["", "## 5. Before: midi (11.3) vs lovelace (11.2), same policy and seeds", "",
            f"midi − lovelace: LEFT {ms(bdiff['L'])} {ci(bdiff['L'])}, RIGHT {ms(bdiff['R'])} {ci(bdiff['R'])}. "
            f"The two 11.3 measurements of before (existing vs fresh run) differ by {ms(bsame)} on LEFT."]
    text = "\n".join(out) + "\n"
    (root / "summary.md").write_text(text)
    print(text)

    arms = list(groups)
    per = lambda f: {g: [rows[k][f] for k in groups[g]] for g in arms}  # noqa: E731
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
    for ax, S, name in zip(axes, "LR", ("LEFT goals (adapted on)", "RIGHT goals (held out)")):
        bars(ax, arms, [("source (trained envs)", GREEN, per("src" + S)),
                        ("target before", GRAY, per("b" + S)),
                        ("target adapted: residual, existing critic", BLUE, per("r_existing" + S)),
                        ("target adapted: residual, fresh critic", PURPLE, per("r_fresh" + S)),
                        ("target adapted: 11.2 full update", ORANGE, per("f" + S))],
             "hit10 (%)", f"hit10, {name}", bridge=False)
        ax.set_ylim(0, 100)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc="upper center", ncol=5)
    fig.text(0.01, 0.005, f"Bars: mean over seeds (n = {len(groups[arms[0]])}, each seed averaged over {len(targets)} "
             "targets); error bars: ± std err over seeds. Source and 11.2 full update from the 11.2 run (lovelace); "
             "before and residual measured in 11.3 (midi).", fontsize=8, color="#6b6b6b")
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    (root / "plots").mkdir(exist_ok=True)
    fig.savefig(root / "plots" / "source_vs_target.png", dpi=140)

    # Δ figure
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, S, name in zip(axes, "LR", ("LEFT goals (adapted on)", "RIGHT goals (held out)")):
        d = lambda x_, y_: {g: [rows[k][x_ + S] - rows[k][y_ + S] for k in groups[g]] for g in arms}  # noqa: E731
        bars(ax, arms, [("residual, existing critic", BLUE, d("r_existing", "b_existing")),
                        ("residual, fresh critic", PURPLE, d("r_fresh", "b_fresh")),
                        ("11.2 full update", ORANGE, d("f", "fb"))],
             "Δ hit10 (points)", f"adapted − before, {name}", zero_line=True)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(root / "plots" / "delta.png", dpi=140)
    print(f"wrote {root}/summary.md, {root}/plots/source_vs_target.png, {root}/plots/delta.png")


if __name__ == "__main__":
    main()
