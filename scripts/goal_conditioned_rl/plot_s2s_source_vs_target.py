"""Sim2sim round 1: source (trained envs) vs target before adaptation vs specialist ceiling, LEFT / RIGHT goals side
by side; one figure, one row per setting (s1_id, s1_ood, s2).

Same layout as the 11.2 many-target source_vs_target figure (summarize_11_2_source.py), from the round-1 pretraining
final evals (runs/crl/s2s/pretrain/<arm>_s<seed>/final_eval.json); no adaptation yet, so no "target adapted" bar.

source        = the pretrained policy on train_envs (16 fixed training-distribution environments, clean sim)
target before = the same policy on the setting's 5 targets (s1_id, s1_ood: clean sim; s2: noisy sim)
LEFT / RIGHT  = the left / right 3 columns of the 5 x 7 lattice (15 goals each; adapt_jg0_dr.left_right), from the
                per-episode min distances (hit10 = min_d < 0.10 m; matches the logged hit10 exactly), 2 launches.
Per seed: mean over its environments and goals; per arm: mean ± std err over the 5 seeds.
--ckpt final (default) is the checkpoint adaptation starts from (the warm buffers were filled with it).

    .venv-jax/bin/python -m scripts.goal_conditioned_rl.plot_s2s_source_vs_target [--ckpt best]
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
from matplotlib.patches import Patch  # noqa: E402

from scripts.goal_conditioned_rl.plot_adapt_11_2_many import BLUE, GRAY, LABELS, style  # noqa: E402
from scripts.goal_conditioned_rl.train_jg0 import lattice_goals  # noqa: E402

GREEN = "#008a17"
ARMS = ["baseline", "ctx_critic", "ctx_actor_critic", "oracle_actor_critic"]
SETTINGS = {"s1_id": "S1-ID (clean sim, 5 ID targets)", "s1_ood": "S1-OOD (clean sim, 5 OOD targets, k = 1, 1, 3, 3, 10)",
            "s2": "S2 (noisy sim, 5 ID targets)"}
HIT = 0.10
PURPLE = "#7a4fc9"  # specialist ceiling


NAVY = "#0b3a75"  # mid-adaptation (inner) bar
LBLUE = "#a9d4f5"  # long-run (e.g. 2M) after bar


def side_hit10(detail, left, right):
    meta, md = np.asarray(detail["meta"]), np.asarray(detail["min_d"])
    goal = meta[:, 2]
    return {s: 100 * float(np.mean(md[np.isin(goal, ids)] < HIT)) for s, ids in (("L", left), ("R", right))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/s2s")
    ap.add_argument("--ckpt", default="final", choices=["final", "best"])
    ap.add_argument("--no-source", action="store_true", help="drop the green source bars (writes *_nosource.png)")
    ap.add_argument("--adapted", action="store_true",
                    help="settings whose 200k adaptation is complete: target before / after from the adaptation runs")
    ap.add_argument("--mid", type=int, default=0,
                    help="with --adapted: also draw the target at this many adaptation steps (e.g. 20000) as a narrower "
                         "dark bar inside each 'after' bar (writes *_mid<k>k.png)")
    ap.add_argument("--adapt-dir", default="adapt", help="with --adapted: e.g. adapt_2m for the 2M-step S1-ID runs")
    ap.add_argument("--after", type=int, default=200000, help="with --adapted: target steps of the 'after' bar")
    ap.add_argument("--settings", nargs="+", default=list(SETTINGS), help="rows of the figure")
    ap.add_argument("--arms", nargs="+", default=ARMS)
    ap.add_argument("--long", default="", help="with --adapted: DIR:STEPS, e.g. adapt_2m:2000000; adds a 'target after "
                    "STEPS' bar pair wherever every seed of an arm has those runs (2M exists for S1-ID, 2 arms)")
    ap.add_argument("--only", nargs="*", default=[], help="restrict a setting's targets, e.g. s1_ood:4 (needs --adapted)")
    a = ap.parse_args()
    ARMS_, SETTINGS_ = a.arms, {k: SETTINGS[k] for k in a.settings}
    # --only s1_ood:4 -> that setting uses only these target indices (adaptation runs and specialists)
    TIDS = {g: list(range(5)) for g in SETTINGS_}
    for spec_ in a.only:
        g, ids = spec_.split(":")
        TIDS[g] = [int(i) for i in ids.split(",")]
        if g == "s1_ood" and TIDS[g] == [4]:
            SETTINGS_[g] = "S1-OOD (clean sim, s1_ood_4 only: all 10 params in edge bands)"
        else:
            SETTINGS_[g] = SETTINGS_[g].split(" (")[0] + f" (targets {', '.join(f'{g}_{i}' for i in TIDS[g])} only)"
    lab = lambda t: f"{t // 1000}k" if t < 1_000_000 else f"{t / 1e6:g}M"  # noqa: E731
    AL, ML = lab(a.after), lab(a.mid) if a.mid else ""
    root = Path(a.root)
    left, right = left_right(lattice_goals(5, 7))
    res = {}  # (arm, seed) -> {group: {L, R}}
    for arm in ARMS_:
        for d in sorted((root / "pretrain").glob(f"{arm}_s[0-9]")):
            f = d / "final_eval.json"
            if f.exists():
                det = json.loads(f.read_text())[a.ckpt]["detail"]
                res[(arm, int(d.name[-1]))] = {g: side_hit10(det[g], left, right) for g in ["train_envs", *SETTINGS_]}
    # specialist ceiling: one specialist per target (seed 0), its best checkpoint, 64 copies of the target x 35 goals
    spec = {}
    for g in SETTINGS_:
        for i in TIDS[g]:
            f = root / "specialists" / f"{g}_{i}_s0" / "final_eval.json"
            if f.exists():
                spec.setdefault(g, []).append(side_hit10(json.loads(f.read_text())["best"]["detail"]["test_id"],
                                                         left, right))
    seeds = {arm: [k for k in res if k[0] == arm] for arm in ARMS_}
    # adapted settings: before / after 200k from runs/crl/s2s/adapt/<setting>/<arm>_s<seed>_<target>/adapt.log (20
    # launches x 15 goals per side, the evaluation adaptation itself logs); only settings with every run finished
    adapted = set()
    if a.adapted:
        for g in SETTINGS_:
            vals = {}
            for (arm, sd) in res:
                runs = []
                for i in TIDS[g]:
                    f = root / a.adapt_dir / g / f"{arm}_s{sd}_{g}_{i}" / "adapt.log"
                    L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
                    ev = {r.get("tag", r.get("transitions")): r for r in L if "left_hit10" in r}
                    if any("all_done" in r for r in L) and "before" in ev and a.after in ev and (not a.mid or a.mid in ev):
                        runs.append(ev)
                if len(runs) == len(TIDS[g]):
                    vals[(arm, sd)] = {k: {s_: 100 * float(np.mean([r[t][f"{side}_hit10"] for r in runs]))
                                           for s_, side in (("L", "left"), ("R", "right"))}
                                       for k, t in (("before", "before"), ("after", a.after))
                                       + ((("mid", a.mid),) if a.mid else ())}
            if len(vals) == len(res):
                adapted.add(g)
                for k, v in vals.items():
                    res[k][g] = v["before"]
                    res[k][g + "_after"] = v["after"]
                    if a.mid:
                        res[k][g + "_mid"] = v["mid"]
    long_arms = {}  # setting -> arms with the long-run bar
    LL = ""
    if a.adapted and a.long:
        ldir, lsteps = a.long.split(":")
        lsteps = int(lsteps)
        LL = lab(lsteps)
        for g in adapted:
            for arm in ARMS_:
                got = {}
                for k in seeds[arm]:
                    runs = []
                    for i in TIDS[g]:
                        f = root / ldir / g / f"{arm}_s{k[1]}_{g}_{i}" / "adapt.log"
                        L = [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []
                        ev = {r.get("tag", r.get("transitions")): r for r in L if "left_hit10" in r}
                        if any("all_done" in r for r in L) and lsteps in ev:
                            runs.append(ev[lsteps])
                    if len(runs) == len(TIDS[g]):
                        got[k] = {s_: 100 * float(np.mean([r[f"{side}_hit10"] for r in runs]))
                                  for s_, side in (("L", "left"), ("R", "right"))}
                if seeds[arm] and len(got) == len(seeds[arm]):
                    long_arms.setdefault(g, []).append(arm)
                    for k, v in got.items():
                        res[k][g + "_long"] = v
    n = sorted({len(v) for v in seeds.values()})
    out = root / "plots"
    out.mkdir(exist_ok=True)
    lines = [f"# Source vs target before ({a.ckpt} checkpoint), hit10 %, mean ± s.e. over seeds (n = {n})", ""]
    sem = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0  # noqa: E731
    ms = lambda v: f"{np.mean(v):.1f} ± {sem(v):.1f}"  # noqa: E731
    mse = lambda v: (float(np.mean(v)), sem(v))  # noqa: E731
    fig, axes = plt.subplots(len(SETTINGS_), 1, figsize=(13, 4.0 * len(SETTINGS_) + (1.4 if len(SETTINGS_) == 1 else 0)), sharey=True, squeeze=False)
    groups = ARMS_ + ["specialist"]
    for ax, (g, gname) in zip(axes[:, 0], SETTINGS_.items()):
        per = lambda grp, side: {arm: [res[k][grp][side] for k in seeds[arm]] for arm in ARMS_  # noqa: E731
                                 if all(grp in res[k] for k in seeds[arm])}
        nmax = (2 + 2 * (g in adapted) + 2 * (not a.no_source) + 2 * bool(long_arms.get(g)))
        for j, arm in enumerate(ARMS_):
            # source L, source R, target L, target R; RIGHT bars hatched
            ser = [(g, GRAY, "L"), (g, GRAY, "R")]
            if g in adapted:
                ser += [(g + "_after", BLUE, "L"), (g + "_after", BLUE, "R")]
            if arm in long_arms.get(g, []):
                ser += [(g + "_long", LBLUE, "L"), (g + "_long", LBLUE, "R")]
            if not a.no_source:
                ser = [("train_envs", GREEN, "L"), ("train_envs", GREEN, "R")] + ser
            w = min(0.2, 0.84 / nmax)
            npair = len(ser) // 2
            for i, (grp, col, side) in enumerate(ser):
                m, se = mse(per(grp, side)[arm])
                x = j - (len(ser) - 1) / 2 * w + i * w + 0.03 * (i // 2 - (npair - 1) / 2)
                ax.bar(x, m, w * 0.92, color=col, edgecolor="white" if col != LBLUE else "#2f6fb0",
                       linewidth=0.8 if col != LBLUE else 0.6, hatch="///" if side == "R" else None)
                if a.mid and grp.endswith("_after"):  # mid-adaptation bar inside the after bar (left half)
                    mm, mse_ = mse(per(g + "_mid", side)[arm])
                    xm = x - w * 0.2
                    ax.bar(xm, mm, w * 0.44, color=NAVY, edgecolor="white", linewidth=0.6,
                           hatch="///" if side == "R" else None, zorder=3)
                    ax.errorbar(xm, mm, yerr=mse_, fmt="none", ecolor="#1f1f1f", elinewidth=1.0, capsize=2, zorder=4)
                    x = x + w * 0.22  # the after bar's error bar on its right half
                ax.errorbar(x, m, yerr=se, fmt="none", ecolor="#1f1f1f", elinewidth=1.1, capsize=2.5, zorder=4)
        sv = spec.get(g, [])
        w = 0.2
        if sv:
            for i, side in enumerate("LR"):
                m, se = mse([t[side] for t in sv])
                x = len(ARMS_) - 0.5 * w + i * w
                ax.bar(x, m, w * 0.92, color=PURPLE, edgecolor="white", linewidth=0.8, hatch="///" if side == "R" else None)
                ax.errorbar(x, m, yerr=se, fmt="none", ecolor="#1f1f1f", elinewidth=1.1, capsize=2.5)
        ax.set_xticks(range(len(groups)), [LABELS[k] for k in ARMS_] + [f"specialist\n(ceiling, {len(sv)} target{'s' if len(sv) != 1 else ''})"])
        ax.set_ylim(0, 100)
        ax.set_ylabel("hit10 (%)", fontsize=9, color="#1f1f1f")
        ax.set_title((gname + f"  ·  target before / after {ML} (inner), {AL} and {LL} (" + ", ".join(
                              LABELS[k_].replace(chr(10), " ") for k_ in long_arms[g]) + ") target steps")
                     if g in long_arms and a.mid else gname + (f"  ·  target before / after {ML} (inner) and {AL} target steps of adaptation (20 launches)" if a.mid else f"  ·  target before / after {AL} target steps of adaptation (20 launches)"
                              if g in adapted else "  ·  target before (pretraining eval, 2 launches)"),
                     loc="left", fontsize=11, color="#1f1f1f")
        style(ax)
        aft = g in adapted
        lines += [f"## {gname}" + (" (target before / after: adaptation runs, 20 launches)" if aft else ""), "",
                  "| arm | source L | source R | target before L | target before R |"
                  + (f" target after {AL} L | target after {AL} R |" if aft else "")
                  + (f" target at {ML} L | target at {ML} R |" if aft and a.mid else "")
                  + (f" target after {LL} L | target after {LL} R |" if g in long_arms else ""),
                  "|---|---|---|---|---|" + ("---|---|" if aft else "") + ("---|---|" if aft and a.mid else "")
                  + ("---|---|" if g in long_arms else "")]
        for arm in ARMS_:
            lines.append(f"| {arm} | {ms(per('train_envs', 'L')[arm])} | {ms(per('train_envs', 'R')[arm])} | "
                         f"{ms(per(g, 'L')[arm])} | {ms(per(g, 'R')[arm])} |"
                         + (f" {ms(per(g + '_after', 'L')[arm])} | {ms(per(g + '_after', 'R')[arm])} |" if aft else "")
                         + (f" {ms(per(g + '_mid', 'L')[arm])} | {ms(per(g + '_mid', 'R')[arm])} |" if aft and a.mid else "")
                         + ((f" {ms(per(g + '_long', 'L')[arm])} | {ms(per(g + '_long', 'R')[arm])} |"
                             if arm in long_arms[g] else " – | – |") if g in long_arms else ""))
        if sv:
            lines.append(f"| specialist ceiling ({len(sv)} target(s), best ckpt) | | | "
                         f"{ms([t['L'] for t in sv])} | {ms([t['R'] for t in sv])} |")
        lines.append("")
    hand = ([] if a.no_source else [Patch(color=GREEN, label="source (trained envs)")]) + [
            Patch(color=GRAY, label="target before")] + (
            [Patch(color=BLUE, label=f"target after {AL} adaptation")] if adapted else []) + (
            [Patch(color=NAVY, label=f"target after {ML} (inner bar)")] if adapted and a.mid else []) + (
            [Patch(facecolor=LBLUE, edgecolor="#2f6fb0", label=f"target after {LL} (" + ", ".join(
                s_.upper().replace("_", "-") for s_ in long_arms) + " only)")] if long_arms else []) + [
            Patch(color=PURPLE, label="specialist ceiling"),
            Patch(facecolor="white", edgecolor="#1f1f1f", label="solid = LEFT goals (to adapt on)"),
            Patch(facecolor="white", edgecolor="#1f1f1f", hatch="///", label="hatched = RIGHT goals (held out)")]
    fig.legend(handles=hand, frameon=False, fontsize=8.3 if a.mid else 9, loc="upper right", ncol=len(hand) if len(ARMS_) > 2 and len(hand) < 7 else (len(hand) + 1) // 2, bbox_to_anchor=(0.995, 0.975))
    fig.suptitle(("Target before" + (" / after" if adapted else "") + " adaptation vs specialist ceiling" if a.no_source
                  else "Source vs target before" + (" / after" if adapted else "") + " adaptation") + f", {a.ckpt} pretraining checkpoint", x=0.01, y=0.99, ha="left",
                 fontsize=12, color="#1f1f1f")
    fig.text(0.01, 0.004, f"Arms: mean ± std err over seeds (n = {n[0] if len(n) == 1 else n}; each seed averaged over its "
             "environments: " + ("" if a.no_source else "source = 16 training-distribution envs, ") + "target = the setting's 5 targets; 2 launches × 15 "
             "goals per side)." + (f"\n{', '.join(s_.upper() for s_ in sorted(adapted))}: target before / after = the adaptation runs' "
             "own evals (20 launches × 15 goals per side; 2-launch pretraining evals favour RIGHT goals)." if adapted else "")
             + "\nSpecialist: one policy per target (1 seed, best checkpoint, 64 copies of its target), "
             "mean ± std err over the 5 targets." + "".join(
             f"\n{g.upper().replace('_', '-')}: target bars and specialist use only {', '.join(f'{g}_{i}' for i in TIDS[g])} "
             f"(no error bar on a single specialist)." for g in SETTINGS_ if len(TIDS[g]) < 5) + "".join(
             f"\n{g.upper().replace('_', '-')}: light-blue bars = the {LL}-step adaptation runs (same seeds, targets and "
             f"starting checkpoint; run only for " + ", ".join(LABELS[k_].replace(chr(10), " ") for k_ in long_arms[g])
             + ")." for g in long_arms), fontsize=8, color="#6b6b6b")
    fig.tight_layout(rect=(0, (0.035 if len(SETTINGS_) > 1 else 0.1) + (0.012 if a.only else 0) + (0.012 if long_arms else 0), 1,
                           (0.965 if len(SETTINGS_) > 1 else 0.9) - (0.015 if len(hand) >= 7 and len(ARMS_) > 2 else 0)))
    mid = (f"_mid{ML}" if a.mid else "") + (f"_long{LL}" if long_arms else "") + "".join(f"_{g.split('_')[-1]}{''.join(map(str, TIDS[g]))}" for g in SETTINGS_ if len(TIDS[g]) < 5) + ("" if a.adapt_dir == "adapt" else f"_{a.adapt_dir}")
    p = out / f"source_vs_target_{'all' if len(SETTINGS_) == 3 else '_'.join(SETTINGS_)}{'' if a.ckpt == 'final' else '_best'}{'_nosource' if a.no_source else ''}{mid}.png"
    fig.savefig(p, dpi=140)
    plt.close(fig)
    print(f"wrote {p}")
    (out / f"source_vs_target{'' if a.ckpt == 'final' else '_best'}{mid}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
