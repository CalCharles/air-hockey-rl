"""Summarize the S2 online TD3 runs, using one paired return per target and seed.

Run as python -m scripts.goal_conditioned_rl.s2_online_summary ROOT --audit.
The --partial flag permits intermediate summaries as checkpoints are copied.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = {
    "A": "Center CRL",
    "B": "Weighted CRL",
    "C": "Uniform CRL",
    "D": "Weighted CRL → fresh actor",
    "E": "Random actions → fresh actor",
    "F": "Center CRL + fitted critics",
    "G": "Task TD3 + fresh critics",
    "H": "Task TD3 + full transfer",
}
PAIRS = {
    "B-A": "Weighted vs center collection",
    "B-C": "Weighted vs uniform collection",
    "B-D": "CRL vs fresh actor after weighted collection",
    "D-E": "Weighted CRL vs random collection for a fresh actor",
    "A-E": "Center CRL transfer vs scratch",
    "B-E": "Weighted CRL transfer vs scratch",
    "F-A": "Fitted vs fresh critics with CRL",
    "H-G": "Full vs actor-only task TD3 transfer",
    "G-A": "Task TD3 vs center CRL with fresh critics",
    "G-B": "Task TD3 vs weighted CRL with fresh critics",
    "H-F": "Full task TD3 vs CRL with fitted critics",
}
STAGES = ["before", "after", "delta"]


def check_transfer(root, df):
    """Check both optimizer histories and measure deterministic actions on collection states."""
    import torch
    from .s2_online import DirectCRL, action, task_actor

    torch.set_num_threads(1)
    sources = {}
    for kind, make_actor in (("fit", DirectCRL), ("task", task_actor)):
        ckpt = torch.load(root / "source" / kind / "transfer.pt", map_location="cpu", weights_only=True)
        if kind == "task":
            source_history = json.loads((root / "source" / kind / "metrics.json").read_text())
            assert ckpt["env_steps"] == max(source_history, key=lambda r: np.mean(r["val"]))["t"]
        net = make_actor()
        net.load_state_dict(ckpt["actor"])
        sources[kind] = (net, ckpt["ua"], ckpt["uq"])
    diagnostics = []
    for row in df.itertuples():
        directory = root / "targets" / f"{row.target}_{row.arm}_{row.seed}"
        ckpt = torch.load(directory / "trained.pt", map_location="cpu", weights_only=True)
        assert (ckpt["arm"], ckpt["target"], ckpt["seed"]) == (row.arm, row.target, row.seed)
        assert (ckpt["ua"], ckpt["uq"]) == (row.ua, row.uq)
        prior_a, prior_q = sources[row.prefit][1:] if pd.notna(row.prefit) else (0, 0)
        assert {int(s["step"]) for s in ckpt["ao"]} == {prior_a + row.ua}
        assert {int(s["step"]) for s in ckpt["qo"]} == {prior_q + row.uq}
        if row.actor == "random":
            torch.manual_seed(200 + row.seed)
            initial = DirectCRL()
        else:
            initial = sources["task" if row.actor == "task" else "fit"][0]
        final = task_actor() if row.actor == "task" else DirectCRL()
        final.load_state_dict(ckpt["actor"])
        assert all(
            not torch.equal(a, b) for a, b in zip(initial.parameters(), final.parameters(), strict=True)
        )
        x = np.load(directory / "replay.npy", mmap_mode="r")[:5000:5, :32].copy()
        a, b = action(initial, x), action(final, x)
        assert np.isfinite(b).all() and np.abs(b).max() <= 1.0
        diagnostics.append(
            dict(
                target=row.target,
                seed=row.seed,
                arm=row.arm,
                prior_a=prior_a,
                prior_q=prior_q,
                actor_updates=row.ua,
                critic_updates=row.uq,
                action_rms_change=np.sqrt(np.mean((b - a) ** 2)),
                before_saturated=np.mean(np.abs(a) >= 0.99),
                after_saturated=np.mean(np.abs(b) >= 0.99),
            )
        )
    return pd.DataFrame(diagnostics)


def per_run(path, audit=False):
    d = json.loads(path.read_text())
    assert path.parent.name == f"{d['target']}_{d['arm']}_{d['seed']}"
    eps = d["episodes"]
    warm = [e for e in eps if e["phase"] == "warm"]
    online = [e for e in eps if e["phase"] == "online"]
    assert sum(e["steps"] for e in warm) == 5000
    assert sum(e["steps"] for e in online) == 29000
    assert d["uq"] == 170000 and d["ua"] == sum(5 * e["steps"] // 20 for e in online)
    assert all(e["uq"] == e["ua"] == 0 for e in warm)
    assert all(e["goal"] == 17 for e in online)
    assert all(x > 0 and np.isfinite(x) for x in d["changes"].values())
    assert d["transitions"] == 34000 + sum(e["steps"] for e in d["before"] + d["after"])
    assert d["transitions"] <= 39000
    row = {
        k: d[k]
        for k in (
            "target",
            "arm",
            "seed",
            "actor",
            "collector",
            "prefit",
            "transitions",
            "uq",
            "ua",
            "host",
            "gpu",
        )
    }
    row["method"] = LABELS[d["arm"]]
    row["before_hash"] = hashlib.sha256(json.dumps(d["before"], sort_keys=True).encode()).hexdigest()
    for name in ["before", "after"]:
        runs = d[name]
        base = 8000000 + d["seed"] * 10
        assert [e["seed"] for e in runs] == list(range(base, base + 10))
        assert all(0 <= e["score"] <= e["steps"] <= 250 for e in runs)
        row[name] = np.mean([e["score"] for e in runs])
        row[name + "_length"] = np.mean([e["steps"] for e in runs])
        row[name + "_contacts"] = np.mean([e["contact_steps"] for e in runs])
        row[name + "_no_contact"] = np.mean([e["contact_steps"] == 0 for e in runs])
    row["delta"] = row["after"] - row["before"]
    row["improved"] = int(row["delta"] > 0)
    row["warm_episodes"] = len(warm)
    row["warm_goals"] = len({e["goal"] for e in warm if e["goal"] >= 0})
    row["adaptive_steps"] = 0
    if d["collector"] == "weighted":
        first = warm[:35]
        assert len({e["goal"] for e in first}) == len(first)
        row["adaptive_steps"] = 5000 - sum(e["steps"] for e in first)
    row["warm_rate"] = sum(e["score"] for e in warm) / 5000
    row["warm_contacts"] = sum(e["contact_steps"] for e in warm)
    row["online_rate"] = sum(e["score"] for e in online) / 29000
    row["online_episodes"] = len(online)
    replay = np.load(path.with_name("replay.npy"), mmap_mode="r")
    assert replay.shape == (34000, 70)
    row["warm_hash"] = hashlib.sha256(replay[:5000]).hexdigest()
    if audit:
        assert np.isfinite(replay).all()
        assert np.isin(replay[:, [34, 35, 69]], [0, 1]).all()
        assert np.abs(replay[:, 32:34]).max() <= 1
        ends = np.flatnonzero(replay[:, 69]) + 1
        np.testing.assert_array_equal(ends, [e["t"] for e in eps])
        np.testing.assert_array_equal(np.diff(np.r_[0, ends]), [e["steps"] for e in eps])
        np.testing.assert_array_equal(
            np.add.reduceat(replay[:, 34], np.r_[0, ends[:-1]]), [e["score"] for e in eps]
        )
        np.testing.assert_array_equal(
            replay[:, 68], np.repeat([e["goal"] for e in eps], [e["steps"] for e in eps])
        )
        other = np.flatnonzero(~replay[:, 69].astype(bool))
        np.testing.assert_array_equal(replay[other, 36:68], replay[other + 1, :32])
        assert (path.parent / "trained.pt").is_file() and (path.parent / "warm_critics.pt").is_file()
    return row


def comparisons(df):
    pivot = df.pivot(index=["target", "seed"], columns="arm", values="after")
    effects = []
    for name, label in PAIRS.items():
        left, right = name.split("-")
        if left not in pivot or right not in pivot:
            continue
        pair = (pivot[left] - pivot[right]).dropna()
        if not len(pair):
            continue
        per_target = pair.groupby(level="target").mean()
        effects.append(
            dict(
                pair=name,
                contrast=label,
                n=len(pair),
                difference=pair.mean(),
                wins=int((pair > 0).sum()),
                ties=int((pair == 0).sum()),
                targets_won=int((per_target > 0).sum()),
                **per_target.to_dict(),
            )
        )
    return pd.DataFrame(effects)


def plot(df, avg, dest):
    """Show return and heterogeneity across environments without treating launches as seeds."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    labels = avg.index
    targets = df.pivot_table(index="arm", columns="target", values="after").loc[labels]
    ink, muted, teal, grid = "#142A42", "#5A697C", "#00756D", "#DFE6ED"
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": ink,
        }
    )
    fig = plt.figure(figsize=(14.6, 7.1), layout=None)
    fig.text(0.035, 0.915, "S2 juggling   /   Transfer and online TD3", fontsize=21, weight="bold")
    fig.text(
        0.035,
        0.855,
        "Mean return on 10 matched launches before and after training  ·  3 seeds per target  ·  Up to 250 steps per episode",
        color=muted,
        fontsize=12,
    )
    fig.text(0.035, 0.764, "Collection and initialization", weight="bold")
    fig.text(0.332, 0.764, "Across five targets", weight="bold")
    fig.text(0.684, 0.764, "Final return by target", weight="bold")
    ax = fig.add_axes([0.332, 0.195, 0.284, 0.513])
    ax2 = fig.add_axes([0.684, 0.195, 0.278, 0.513])
    y = np.arange(len(labels))
    hi = max(avg.before.max(), avg.after.max())
    lo = max(0, min(avg.before.min(), avg.after.min()) - 0.18 * hi)
    ax.set(xlim=(lo, hi * 1.17), ylim=(len(labels) - 0.5, -0.5), yticks=[])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=grid)
    ax.tick_params(axis="x", length=0, pad=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.hlines(y, avg.before, avg.after, color="#94A5B3", linewidth=3)
    ax.scatter(
        avg.before, y, s=88, facecolor="white", edgecolor=muted, linewidth=1.7, zorder=3, label="Before"
    )
    ax.scatter(avg.after, y, s=60, facecolor=teal, edgecolor="white", zorder=4, label="After")
    for yi, arm in enumerate(labels):
        line_y = 0.195 + 0.513 * (1 - (yi + 0.5) / len(labels))
        fig.text(0.035, line_y, arm, weight="bold", color=teal, va="center")
        fig.text(0.057, line_y, LABELS[arm], va="center", fontsize=11)
        direction = 1 if avg.after[arm] >= avg.before[arm] else -1
        for value, side, color, weight in (
            (avg.before[arm], -direction, muted, "normal"),
            (avg.after[arm], direction, teal, "bold"),
        ):
            ax.annotate(
                f"{value:.1f}",
                (value, yi),
                xytext=(side * 10, 0),
                textcoords="offset points",
                color=color,
                weight=weight,
                va="center",
                ha="left" if side > 0 else "right",
            )
    for j in (2.5, 4.5, 5.5):
        if j < len(labels) - 0.5:
            ax.axhline(j, color=grid, lw=0.8)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.125), frameon=False, ncol=2, borderaxespad=0)
    cmap = LinearSegmentedColormap.from_list("cells", ["#F4F7FA", "#B6E4DA", "#00756D", "#134058"])
    lo, hi = targets.values.min(), targets.values.max()
    ax2.imshow(targets.values, cmap=cmap, aspect="auto", vmin=lo, vmax=hi)
    ax2.set(xticks=np.arange(len(targets.columns)), xticklabels=targets.columns, yticks=[])
    ax2.tick_params(axis="x", length=0, pad=8)
    for sp in ax2.spines.values():
        sp.set_visible(False)
    for j in range(len(targets.columns) - 1):
        ax2.axvline(j + 0.5, color="white", lw=2)
    for i in range(len(labels)):
        if i > 0:
            ax2.axhline(i - 0.5, color="white", lw=2)
        for j, v in enumerate(targets.values[i]):
            ax2.text(
                j,
                i,
                f"{v:.1f}",
                ha="center",
                va="center",
                color="white" if v > lo + 0.54 * (hi - lo) else ink,
                weight="bold",
            )
    fig.text(
        0.035,
        0.054,
        "Each run uses 5,000 frozen collection steps and 29,000 online steps. The task TD3 actor uses the juggling reward in source simulation.",
        color=muted,
        fontsize=10,
    )
    fig.savefig(dest / "returns.png", dpi=170)
    plt.close(fig)


def summarize(root, audit=False, partial=False):
    rows = [per_run(p, audit) for p in sorted((root / "targets").glob("*/result.json"))]
    actual = {(r["target"], r["seed"], r["arm"]) for r in rows}
    expected = {(f"s2_{t}", s, a) for t in range(5) for s in range(3) for a in LABELS}
    assert actual <= expected and len(actual) == len(rows)
    if not partial:
        assert actual == expected, sorted(expected - actual)
    if not rows:
        raise FileNotFoundError("No completed S2 runs")
    df = pd.DataFrame(rows).sort_values(["arm", "target", "seed"])
    dest = root / "partial" if partial else root
    dest.mkdir(exist_ok=True)
    groups = df.groupby("arm")
    avg = groups[
        STAGES
        + [
            "warm_rate",
            "warm_contacts",
            "adaptive_steps",
            "online_rate",
            "before_length",
            "after_length",
            "before_contacts",
            "after_contacts",
            "before_no_contact",
            "after_no_contact",
        ]
    ].mean()
    avg.insert(0, "method", groups["method"].first())
    avg.insert(1, "n", groups.size())
    avg["improved"] = groups["improved"].sum()
    avg["min_steps"] = groups["transitions"].min()
    avg["max_steps"] = groups["transitions"].max()
    per_target = df.groupby(["arm", "target"])[STAGES].agg(["mean", "std", "size"])
    per_target.columns = ["_".join(k) for k in per_target.columns]
    comp = comparisons(df)
    df.to_csv(dest / "runs.csv", index=False)
    avg.to_csv(dest / "summary.csv")
    per_target.to_csv(dest / "by_target.csv")
    comp.to_csv(dest / "contrasts.csv", index=False)
    print(avg[["n", *STAGES, "improved", "warm_rate", "adaptive_steps", "max_steps"]].round(2))
    print(df.pivot_table(index="target", columns="arm", values="after").round(1))
    if len(comp):
        print(comp.drop(columns="contrast").to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    pairings = []
    for (target, seed), block in df.groupby(["target", "seed"]):
        for group in ("AF", "BD", "GH"):
            selected = block.loc[block.arm.isin(list(group))].set_index("arm")
            if len(selected) == 2:
                pairings.append(
                    dict(
                        target=target,
                        seed=seed,
                        pair=group,
                        identical_warmup=selected.warm_hash.nunique() == 1,
                    )
                )
    if pairings:
        match = pd.DataFrame(pairings)
        match.to_csv(dest / "warmup_pairs.csv", index=False)
        print(match.groupby("pair").identical_warmup.agg(["sum", "size"]))
    if audit:
        assert df.groupby(["target", "seed", "actor"]).before_hash.nunique().eq(1).all()
        check_transfer(root, df).to_csv(dest / "checkpoints.csv", index=False)
    if not partial:
        plot(df, avg, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    summarize(args.root, args.audit, args.partial)
