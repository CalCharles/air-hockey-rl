"""Training curves of the zero-shot below-table runs (run_zeroshot_below.sh): val_id stop and hit10 (16 env copies x
35 fixed goals of the run's own region, every 1M steps) and the collection stop rate, per seed; best checkpoint and
the early-stop point marked. Run: python scripts/goal_conditioned_rl/plot_zeroshot_below_curves.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/var/local/rohanp/crl_zeroshot/runs")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/var/local/rohanp/crl_zeroshot/plots")
COLORS = ["#257de0", "#e8730c", "#2a9d5c", "#c2407a", "#7a5cc2"]


def load(run):
    L = [json.loads(l) for l in open(run / "train.log") if l.startswith("{")]
    ev = [x for x in L if x.get("eval")]
    rd = [x for x in L if "round" in x and "episodes" in x]
    done = [x for x in L if "done" in x][-1]
    return ev, rd, done


fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex="row")
for r, region in enumerate(["upper", "below"]):
    for s in range(5):
        ev, rd, done = load(ROOT / f"{region}_s{s}")
        x = [e["steps"] / 1e6 for e in ev]
        c = COLORS[s]
        for k, (key, src) in enumerate([("val_id_stop", ev), ("val_id_hit10", ev), ("collect_stop", rd)]):
            ax = axes[r, k]
            xs = [e["steps"] / 1e6 for e in src]
            ax.plot(xs, [100 * e[key] for e in src], color=c, lw=1.6, label=f"s{s}")
            tkey = {"val_id_stop": "train_goals_stop", "val_id_hit10": "train_goals_hit10"}.get(key)
            if tkey and any(tkey in e for e in ev):  # train-performance curve (goals commanded in training)
                ax.plot([e["steps"] / 1e6 for e in ev if tkey in e], [100 * e[tkey] for e in ev if tkey in e],
                        color=c, lw=1.1, ls="--", alpha=0.8)
            if k < 2:
                b = done["best"]["steps"] / 1e6
                yb = [100 * e[key] for e in ev if e["steps"] / 1e6 == b][0]
                ax.scatter([b], [yb], color=c, s=40, zorder=5, edgecolor="white", linewidth=1)
    titles = ["stop %: val (solid, fixed goals) / train (dashed)", "hit10 %: val (solid) / train (dashed)", "collection stop % (training episodes)"]
    for k in range(3):
        ax = axes[r, k]
        ax.set_title(f"{region} specialists: {titles[k]}", fontsize=10)
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 100)
        ax.set_xlabel("env steps (M)")
    axes[r, 0].legend(fontsize=8, frameon=False, loc="lower right")
fig.suptitle("CRL zero-shot experiment, training curves (dot = best-by-val checkpoint; line end = end of training)",
             fontsize=11)
fig.tight_layout()
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "zeroshot_below_train_curves.png", dpi=140)
print(OUT / "zeroshot_below_train_curves.png")
