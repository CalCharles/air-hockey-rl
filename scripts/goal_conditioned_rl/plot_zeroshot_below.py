"""Bar plot + table for the zero-shot below-table-goal experiment (2027-01-01; runs of run_zeroshot_below.sh).

Metric: stop only (puck within 10 cm of the commanded goal AND speed < 0.10 m/s at some step of the 600-step
episode), on the fixed eval items: 64 near-identical copies of the clean s1_id_0 env x 35 fixed uniform goals,
each item with its own launch seed. Bars (mean +- s.e. over seeds, dots = seeds):
  upper specialist on upper goals       in-region reference  (upper_s*/final_eval.json, best ckpt)
  below specialist on below goals       ceiling              (below_s*/final_eval.json, best ckpt)
  upper specialist on below goals       zero-shot            (eval_zs_s*: the upper best ckpt, commanded the goal)
  upper specialist, upper goal commanded, scored on below goals    goal-ignoring floor (eval_cmdup_s*)
  action 0                              do-nothing floor     (eval_zero)

Run: python scripts/goal_conditioned_rl/plot_zeroshot_below.py [--root /var/local/rohanp/crl_zeroshot/runs]
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED_COLORS = ["#257de0", "#e8730c", "#2a9d5c", "#c2407a", "#7a5cc2"]  # = the training-curve plots


def stop_of(path, tag):
    d = json.loads(Path(path).read_text())
    return float(d[tag]["summary"]["test_id"]["stop"]), float(d[tag]["summary"]["test_id"]["hit10"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/var/local/rohanp/crl_zeroshot/runs")
    ap.add_argument("--out", default="/var/local/rohanp/crl_zeroshot/plots")
    ap.add_argument("--ckpt", default="best", choices=["best", "final"],
                    help="specialist checkpoint for every bar (final = no checkpoint selection)")
    ap.add_argument("--title", default="CRL zero-shot to below-table goals, clean s1_id_0 env")
    a = ap.parse_args()
    ck = a.ckpt
    zs = "eval_zs_s*" if ck == "best" else "eval_zs_final_s*"
    cu = "eval_cmdup_s*" if ck == "best" else "eval_cmdup_final_s*"
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    bars = [  # label, glob, final_eval tag, role
        ("Upper specialist\non upper goals\n(reference)", "upper_s*/final_eval.json", ck, "main"),
        ("Below specialist\non below goals\n(ceiling)", "below_s*/final_eval.json", ck, "main"),
        ("Upper specialist\non below goals\n(zero-shot)", f"{zs}/final_eval.json", "final", "main"),
        ("Upper specialist,\nupper goal commanded\n(goal-ignoring floor)", f"{cu}/final_eval.json", "final",
         "floor"),
        ("Action 0\n(do-nothing floor)", "eval_zero/final_eval.json", "final", "floor"),
    ]
    rows = []
    for label, pat, tag, role in bars:
        files = sorted(root.glob(pat))
        vals = np.array([stop_of(f, tag) for f in files]) if files else np.zeros((0, 2))
        rows.append(dict(label=label, role=role, files=[str(f) for f in files], stop=vals[:, 0].tolist(),
                         hit10=vals[:, 1].tolist()))

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    colors = {"main": "#a9c8ef", "floor": "#d4d4d4"}
    for i, r in enumerate(rows):
        v = 100 * np.array(r["stop"])
        if len(v) == 0:
            continue
        m = v.mean()
        se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
        ax.bar(i, m, width=0.62, color=colors[r["role"]], zorder=2)
        if len(v) > 1:
            ax.errorbar(i, m, yerr=se, color="#191919", lw=1.2, capsize=4, zorder=3)
        seeds = [int(Path(f).parent.name.rsplit("_s", 1)[1]) if "_s" in Path(f).parent.name else 0
                 for f in r["files"]]
        xs = np.full(len(v), i) + (np.linspace(-0.16, 0.16, len(v)) if len(v) > 1 else 0)
        for x_, y_, sd in zip(np.atleast_1d(xs), v, seeds):
            ax.scatter([x_], [y_], s=26, color=SEED_COLORS[sd % 5], edgecolor="white", linewidth=0.8, zorder=4,
                       label=f"seed {sd}" if i == 0 else None)
        ax.text(i, max(m + se, v.max()) + 2.5, f"{m:.1f}%" + (f"\n±{se:.1f}" if len(v) > 1 else ""), ha="center",
                va="bottom", fontsize=9, color="#191919")
    ax.set_xticks(range(len(rows)), [r["label"] for r in rows], fontsize=8.5)
    ax.set_ylabel("stop success (%)\nwithin 10 cm AND speed < 0.10 m/s")
    ax.set_ylim(0, 118)
    ax.grid(axis="y", color="#e6e6e6", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    n = [len(r["stop"]) for r in rows]
    ax.set_title(f"{a.title} ({ck} checkpoints; seeds per bar: {n})", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper right", ncol=5)
    fig.tight_layout()
    stem = "zeroshot_below_stop" + ("" if ck == "best" else "_final")
    fig.savefig(out / f"{stem}.png", dpi=160)
    (out / f"{stem}.json").write_text(json.dumps(rows, indent=1))
    with open(out / f"{stem}.md", "w") as f:
        f.write("| bar | seeds | stop % (mean ± s.e.) | per seed | hit10 % (mean) |\n|---|---|---|---|---|\n")
        for r in rows:
            v = 100 * np.array(r["stop"])
            h = 100 * np.array(r["hit10"])
            if len(v) == 0:
                continue
            se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else float("nan")
            f.write(f"| {r['label'].replace(chr(10), ' ')} | {len(v)} | {v.mean():.1f} ± {se:.1f} | "
                    f"{', '.join(f'{x:.1f}' for x in v)} | {h.mean():.1f} |\n")
    print((out / f"{stem}.md").read_text())


if __name__ == "__main__":
    main()
