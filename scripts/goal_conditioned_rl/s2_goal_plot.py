"""Plot paired S2 goal diagnostics, using only launches complete across all targets."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from .train_jg0 import lattice_goals


def read(folder, pattern):
    return pd.concat([pd.read_csv(p).assign(target=p.name[:4], method=p.name.split("_")[2])
                      for p in sorted(folder.glob(pattern))], ignore_index=True)


def main(folder, out):
    grid = read(folder, "*grid*.csv")
    assert not grid.duplicated(["target", "seed", "goal"]).any()
    n = grid.groupby("seed").size()
    grid = grid[grid.seed.isin(n[n == 175].index)].copy()
    count = grid.seed.nunique()
    assert count and (count == 100 or folder.name == "preview")
    grid["10+ contacts"] = 100 * (grid.hits >= 10)
    metrics = ["return", "hits", "10+ contacts", "steps"]
    table = grid.groupby(["target", "goal"])[metrics].mean()
    table.to_csv(out.with_suffix(".csv"))
    fig, axes = plt.subplots(4, 5, figsize=(17, 10), layout="constrained")
    fig.suptitle(f"Frozen CRL  ·  S2 juggling  |  {count} paired launches per goal"
                 + ("  ·  PRELIMINARY" if count < 100 else ""), fontsize=17)
    for row, label in enumerate(["Mean return", "Contact steps", "≥10 contacts (%)", "Episode length"]):
        vals = table[metrics[row]]
        for t, ax in enumerate(axes[row]):
            z = vals.loc[f"s2_{t}"].to_numpy().reshape(5, 7)
            im = ax.imshow(z, vmin=0, vmax=vals.max(), cmap="viridis")
            if not t:
                ax.set_ylabel(label)
            if not row:
                ax.set_title(f"S2 · {t}")
            ax.set_xticks(range(7), [f"{y:.2f}" for y in lattice_goals()[:7,1]], fontsize=7)
            ax.set_yticks(range(5), [f"{x:.2f}" for x in lattice_goals()[::7,0]], fontsize=7)
            for (i,j), value in np.ndenumerate(z):
                ax.text(j, i, f"{value:.1f}" if row == 1 else f"{value:.0f}",
                        ha="center", va="center", fontsize=8,
                        color="white" if value < vals.max()*.55 else "black")
        fig.colorbar(im, ax=axes[row,:], shrink=.8)
    fig.savefig(out, dpi=150)
    if len(list(folder.glob("*.csv"))) == 40:
        trials = read(folder, "s2_?_[cwu]*.csv")
        groups = ["target", "method", "trial"]
        assert len(trials.groupby(groups)) == 100
        assert trials.groupby(groups).steps.sum().eq(35000).all()
        trials[trials.censored == 0].groupby(groups)[["return","hits","steps"]].mean().to_csv(
            out.parent / "collection_means.csv")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
