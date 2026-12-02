"""Summary of adapt_warm_jg0_dr.py runs (spec 11.2 with a warm replay): per arm x condition, left (adapted) vs right
(held-out) hit10 before / after, the paired gap, the specialists' ceiling, and the curves over the budget.

    .venv/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_2_warm --root runs/crl/adapt_11_2_warm

Writes <root>/summary.md and <root>/plots/{warm_curves,warm_after_bars}.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ["baseline", "ctx_critic", "ctx_critic_encfrozen", "ctx_actor_critic", "ctx_actor_critic_encfrozen",
        "oracle_actor_critic"]
LABEL = {"baseline": "baseline (no context)", "ctx_critic": "h → critic (enc trained)",
         "ctx_critic_encfrozen": "h → critic (enc frozen)", "ctx_actor_critic": "h → actor + critic (enc trained)",
         "ctx_actor_critic_encfrozen": "h → actor + critic (enc frozen)",
         "oracle_actor_critic": "oracle → actor + critic"}
COLOR = {"baseline": "#257de0", "ctx_critic": "#f47230", "ctx_critic_encfrozen": "#f47230",
         "ctx_actor_critic": "#00b894", "ctx_actor_critic_encfrozen": "#00b894", "oracle_actor_critic": "#f2a600"}
MARKER = {"baseline": "o", "ctx_critic": "s", "ctx_critic_encfrozen": "s", "ctx_actor_critic": "^",
          "ctx_actor_critic_encfrozen": "^", "oracle_actor_critic": "D"}
CONDS = ["mix", "append_target", "append_dr", "fresh"]
CLABEL = {"mix": "mix 50/50", "append_target": "append target", "append_dr": "append DR (no target)",
          "fresh": "fresh target-only"}


def load(root):
    data, spec = {}, {}
    for d in sorted(root.iterdir()):
        f = d / "results.json"
        if not d.is_dir() or not f.exists():
            continue
        res = json.loads(f.read_text())
        if d.name.startswith("specialist_"):
            spec.update({k: v["before"] for k, v in res.items() if "before" in v})
            continue
        if "_s" not in d.name:
            continue
        arm, seed = d.name.rsplit("_s", 1)
        for tk, rec in res.items():
            data.setdefault(arm, []).append((int(seed), tk, rec))
    return data, spec


def ms(x):
    x = np.asarray(x, float) * 100
    return f"{x.mean():.1f} ± {x.std():.1f}" if len(x) else "-"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/crl/adapt_11_2_warm")
    root = Path(ap.parse_args().root)
    data, spec = load(root)
    arms = [x for x in ARMS if x in data]
    tks = sorted({tk for arm in arms for _, tk, _ in data[arm]})
    L = ["# Spec 11.2 with a warm replay: left (adapted) vs right (held-out) goals", "",
         "hit10 (%) in the target sim, mean ± std over (seed, target) pairs; 20 launches per goal; after = end of "
         "the 20k-step budget (U = 2000 updates). gap = Δright − Δleft per pair (mean ± se; negative = the "
         "held-out goals lose more).", "", "## Targets: before adaptation vs specialist", "",
         "| target | specialist left | specialist right | DR arms before left | DR arms before right |",
         "|---|---|---|---|---|"]
    for tk in tks:
        sp = spec.get(tk, {})
        bl = [r["before"]["left_hit10"] for arm in arms for _, t, r in data[arm] if t == tk]
        br = [r["before"]["right_hit10"] for arm in arms for _, t, r in data[arm] if t == tk]
        L.append(f"| {tk} | {100 * sp['left_hit10']:.1f} | {100 * sp['right_hit10']:.1f} | {ms(bl)} | {ms(br)} |"
                 if sp else f"| {tk} | - | - | {ms(bl)} | {ms(br)} |")
    L.append("")
    for cond in CONDS:
        L += [f"## {CLABEL[cond]}", "",
              "| arm | n | left before | left after | Δ left | right before | right after | Δ right | gap (± se) |",
              "|---|---|---|---|---|---|---|---|---|"]
        for arm in arms:
            rows = [(r["before"], r["runs"][cond][-1]) for _, _, r in data[arm] if cond in r.get("runs", {})]
            if not rows:
                continue
            lb, la = np.array([b["left_hit10"] for b, _ in rows]), np.array([x["left_hit10"] for _, x in rows])
            rb, ra = np.array([b["right_hit10"] for b, _ in rows]), np.array([x["right_hit10"] for _, x in rows])
            gap = ((ra - rb) - (la - lb)) * 100
            L.append(f"| {LABEL[arm]} | {len(rows)} | {ms(lb)} | {ms(la)} | {ms(la - lb)} | {ms(rb)} | {ms(ra)} | "
                     f"{ms(ra - rb)} | {gap.mean():+.1f} ± {gap.std() / np.sqrt(len(gap)):.1f} |")
        L.append("")
    L += ["## Curves (mean over pairs): left / right hit10 at 0, 5k, 10k, 15k, 20k steps", "",
          "| arm | condition | left | right |", "|---|---|---|---|"]
    for arm in arms:
        for cond in CONDS:
            cl = [[r["before"]["left_hit10"]] + [c["left_hit10"] for c in r["runs"][cond]]
                  for _, _, r in data[arm] if cond in r.get("runs", {})]
            cr = [[r["before"]["right_hit10"]] + [c["right_hit10"] for c in r["runs"][cond]]
                  for _, _, r in data[arm] if cond in r.get("runs", {})]
            if cl:
                f = lambda c: " → ".join(f"{v:.0f}" for v in np.mean(c, 0) * 100)
                L.append(f"| {LABEL[arm]} | {CLABEL[cond]} | {f(cl)} | {f(cr)} |")
    L += ["", "## Per target (arms and seeds pooled): after (left / right)", "",
          "| target | before | " + " | ".join(CLABEL[c] for c in CONDS) + " |", "|---" * (len(CONDS) + 2) + "|"]
    for tk in tks:
        recs = [r for arm in arms for _, t, r in data[arm] if t == tk]
        cells = [f"{100 * np.mean([r['before']['left_hit10'] for r in recs]):.0f} / "
                 f"{100 * np.mean([r['before']['right_hit10'] for r in recs]):.0f}"]
        for cond in CONDS:
            rr = [r["runs"][cond][-1] for r in recs if cond in r.get("runs", {})]
            cells.append(f"{100 * np.mean([x['left_hit10'] for x in rr]):.0f} / "
                         f"{100 * np.mean([x['right_hit10'] for x in rr]):.0f}" if rr else "-")
        L.append(f"| {tk} | " + " | ".join(cells) + " |")
    L.append("")
    (root / "summary.md").write_text("\n".join(L))
    print("\n".join(L))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = root / "plots"
    plots.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.titlesize": 11})
    fig, axes = plt.subplots(2, len(CONDS), figsize=(4.0 * len(CONDS), 7), sharex=True, sharey=True, squeeze=False)
    for ci, cond in enumerate(CONDS):
        for ri, side in enumerate(("left", "right")):
            ax = axes[ri, ci]
            for arm in arms:
                cur = [[r["before"][f"{side}_hit10"]] + [c[f"{side}_hit10"] for c in r["runs"][cond]]
                       for _, _, r in data[arm] if cond in r.get("runs", {})]
                xs = [[0] + [c["transitions"] for c in r["runs"][cond]] for _, _, r in data[arm]
                      if cond in r.get("runs", {})]
                if not cur:
                    continue
                frozen = arm.endswith("encfrozen")
                ax.plot(np.array(xs[0]) / 1000, np.mean(cur, 0) * 100, color=COLOR[arm], marker=MARKER[arm], ms=7,
                        lw=2, ls="--" if frozen else "-", label=LABEL[arm],
                        markerfacecolor="white" if frozen else COLOR[arm],
                        markeredgecolor=COLOR[arm] if frozen else "white", markeredgewidth=1.5)
            ax.grid(axis="y", color="#e6e6e6", lw=0.8)
            ax.set_ylim(0, 100)
            if ri == 0:
                ax.set_title(CLABEL[cond])
            else:
                ax.set_xlabel("env steps in the 20k budget (k)")
            if ci == 0:
                ax.set_ylabel(f"{'LEFT (adapted)' if side == 'left' else 'RIGHT (held out)'}: hit10 (%)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Warm replay: hit10 over the budget, mean over seeds × targets")
    fig.tight_layout()
    fig.savefig(plots / "warm_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # after-minus-before per condition (left vs right), arms as groups
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    w = 0.8 / max(len(arms), 1)
    for si, side in enumerate(("left", "right")):
        ax = axes[si]
        for ai, arm in enumerate(arms):
            vals = []
            for cond in CONDS:
                d = [r["runs"][cond][-1][f"{side}_hit10"] - r["before"][f"{side}_hit10"] for _, _, r in data[arm]
                     if cond in r.get("runs", {})]
                vals.append(np.mean(d) * 100 if d else np.nan)
            frozen = arm.endswith("encfrozen")
            ax.bar(np.arange(len(CONDS)) + (ai - (len(arms) - 1) / 2) * w, vals, w * 0.9, color=COLOR[arm],
                   label=LABEL[arm], hatch="//" if frozen else None, edgecolor="white" if not frozen else COLOR[arm],
                   alpha=0.55 if frozen else 1.0)
        ax.axhline(0, color="#9c9c9c", lw=0.8)
        ax.set_xticks(np.arange(len(CONDS)), [CLABEL[c] for c in CONDS])
        ax.set_title(f"{'LEFT (adapted)' if side == 'left' else 'RIGHT (held out)'} goals")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    axes[0].set_ylabel("Δ hit10 after − before (points)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    fig.savefig(plots / "warm_after_bars.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
