"""Loss / error curves of the zero-shot below-table runs (run_zeroshot_below.sh). Training losses are the jg0 learner's
per-round values (mean over the round's 2000 updates, on replay batches): critic InfoNCE loss, actor loss, the
critic's logsumexp, the entropy temperature alpha. No validation loss is computed by the trainer; the validation
error shown is val_id mean closest puck-goal distance (m) over the eval episodes.
Run: python scripts/goal_conditioned_rl/plot_zeroshot_below_losses.py"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else "/var/local/rohanp/crl_zeroshot/runs")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/var/local/rohanp/crl_zeroshot/plots")
COLORS = ["#257de0", "#e8730c", "#2a9d5c", "#c2407a", "#7a5cc2"]
PANELS = [("critic_loss", "critic loss (InfoNCE, train)", "rd"), ("actor_loss", "actor loss (train)", "rd"),
          ("logsumexp", "critic logsumexp (train)", "rd"), ("alpha", "entropy temperature alpha", "rd"),
          ("val_id_min_dist", "val error: mean closest distance to goal (m)", "ev")]

fig, axes = plt.subplots(2, len(PANELS), figsize=(19, 7.2))
for r, region in enumerate(["upper", "below"]):
    for s in range(5):
        L = [json.loads(l) for l in open(ROOT / f"{region}_s{s}" / "train.log") if l.startswith("{")]
        src = {"rd": [x for x in L if "episodes" in x and not x.get("random")], "ev": [x for x in L if x.get("eval")]}
        for k, (key, title, which) in enumerate(PANELS):
            d = [x for x in src[which] if key in x]
            axes[r, k].plot([x["steps"] / 1e6 for x in d], [x[key] for x in d], color=COLORS[s], lw=1.5,
                            label=f"s{s}")
    for k, (_, title, _) in enumerate(PANELS):
        ax = axes[r, k]
        ax.set_title(f"{region}: {title}", fontsize=9.5)
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlabel("env steps (M)")
    axes[r, 0].legend(fontsize=8, frameon=False)
fig.suptitle("CRL zero-shot experiment: loss and error curves (upper = pretrained policies, below = ceiling)",
             fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "zeroshot_below_loss_curves.png", dpi=130)
print(OUT / "zeroshot_below_loss_curves.png")
