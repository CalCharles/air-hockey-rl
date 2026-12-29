"""Audit and summarize the independent S2 juggling TD3 specialists.

python -m scripts.goal_conditioned_rl.s2_oracle_summary ROOT [--transfer EARLIER_S2_ROOT] [--audit]
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .s2_oracle import BUDGET, INTERVAL, TARGETS, TEST, VALIDATION, mean

FINAL = 2_000_000


def check_scores(rows, launches):
    assert [row["seed"] for row in rows] == launches
    assert all(0 <= row["score"] <= row["steps"] <= 250 for row in rows)
    assert all(0 <= row["contact_steps"] <= row["steps"] for row in rows)


def audit_policy(path, result, step):
    import torch

    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    for k in ("target", "seed", "params", "host", "gpu"):
        assert checkpoint[k] == result[k]
    assert checkpoint["env_steps"] == step and checkpoint["actor_type"] == "DeterministicAgent"
    assert checkpoint["uq"] == (step - 20_000) // 40 * 12
    assert checkpoint["ua"] == checkpoint["uq"] // 4
    for key, updates in (("ao", "ua"), ("qo", "uq")):
        assert {int(o["step"]) for o in checkpoint[key]} == {checkpoint[updates]}
    for model in ("actor", "critic", "actor_target", "critic_target"):
        assert all(torch.isfinite(x).all() for x in checkpoint[model].values())


def read_run(path, audit):
    d = json.loads(path.read_text())
    target, seed = d["target"], d["seed"]
    assert path.parent.name == f"{target}_s{seed}"
    assert d["params"] == TARGETS[target] and d["limit"] == FINAL
    assert d["ua"] == 148500 and d["uq"] == 594000
    record = {k: d[k] for k in ("target", "seed", "host", "gpu", "selected", "uq", "ua")}
    launches = TEST[10 * seed : 10 * seed + 10]
    assert d["budget"] == json.loads((path.parent / "budget.json").read_text())
    check_scores(d["budget"], launches)
    record["matched_34k"] = mean(d["budget"])
    record["budget_total"] = BUDGET + sum(x["steps"] for x in d["budget"])
    assert record["budget_total"] < 40_000
    history = d["history"]
    assert history == json.loads((path.parent / "validation.json").read_text())
    assert [h["t"] for h in history] == list(range(INTERVAL, FINAL + 1, INTERVAL))
    assert not set(VALIDATION).intersection(TEST)
    curve = []
    for h in history:
        check_scores(h["val"], VALIDATION)
        assert mean(h["val"]) == h["mean"] and np.isfinite(h["losses"]).all()
        curve.append(dict(target=target, seed=seed, step=h["t"], validation=h["mean"]))
    assert max(history, key=lambda h: h["mean"])["t"] == d["selected"]
    if audit:
        for step in [BUDGET] + [h["t"] for h in history]:
            audit_policy(path.parent / f"step_{step}.pt", d, step)
    for tag, step in (("1m", 1_000_000), ("2m", FINAL), ("selected", d["selected"])):
        episodes = d["tests"][str(step)]
        check_scores(episodes, TEST)
        record["test_" + tag] = mean(episodes)
        record["matched_" + tag] = mean([x for x in episodes if x["seed"] in launches])
        record["length_" + tag] = np.mean([x["steps"] for x in episodes])
        record["contacts_" + tag] = np.mean([x["contact_steps"] for x in episodes])
        record["full_length_" + tag] = np.mean([x["steps"] == 250 for x in episodes])
    return record, curve


def paired(df, transfer):
    previous = pd.read_csv(transfer / "runs.csv")
    base = previous.pivot(index=["target", "seed"], columns="arm", values="after")
    base = base[["B", "E", "G", "H"]].rename(
        columns={"B": "crl_weighted", "E": "scratch_adapt", "G": "td3_actor", "H": "td3_full"}
    )
    original = previous.pivot(index=["target", "seed"], columns="arm", values="before")
    base["crl_frozen"] = original.B
    base["td3_frozen"] = original.H
    current = df.set_index(["target", "seed"])[
        ["matched_34k", "matched_1m", "matched_2m", "matched_selected"]
    ]
    comp = current.join(base, validate="one_to_one")
    assert not comp.isna().any().any()
    for col in ("crl_weighted", "td3_full", "matched_34k"):
        comp["gap_vs_" + col] = comp.matched_2m - comp[col]
    return comp


def common_test(root, df):
    """Compare returns on the identical 100 launches, with a single row per frozen control."""
    controls = pd.read_csv(root / "controls.csv")
    assert controls.mismatches.sum() == 0 and controls.original_episodes.sum() == 900
    assert not controls.duplicated(["target", "seed", "method"]).any()
    for row in controls.itertuples():
        episodes = json.loads((root / "controls" / f"{row.target}_{row.method}_{row.seed}.json").read_text())
        check_scores(episodes, TEST)
        assert np.isclose(row.score, mean(episodes))
    reference = controls.pivot_table(index="target", columns="method", values="score")
    direct = df.groupby("target")[["test_1m", "test_2m", "test_selected"]].mean()
    table = reference.join(direct, validate="one_to_one")
    assert table.shape == (5, 9) and not table.isna().any().any()
    table["gap_vs_full_transfer"] = table.test_2m - table.td3_full
    table["gap_vs_weighted_crl"] = table.test_2m - table.crl_weighted
    table.loc["mean"] = table.mean()
    table.to_csv(root / "common_test.csv")
    print("Identical 100-launch test set")
    print(table.round(2).to_string())


def confirmation(root, df, val):
    """Check the fresh launches and separate variation across seeds from variation across resets."""
    from .s2_oracle_compare import CONFIRM

    scores = pd.read_csv(root / "confirmation_runs.csv")
    selected = df.set_index(["target", "seed"]).selected
    assert not set(CONFIRM).intersection(VALIDATION + TEST)
    assert not scores.duplicated(["target", "seed", "method"]).any()
    launch_scores = {}
    for r in scores.itertuples():
        path = root / "confirmation" / f"{r.target}_{r.method}_{r.seed}.json"
        episodes = json.loads(path.read_text())
        check_scores(episodes, CONFIRM)
        assert np.isclose(mean(episodes), r.score)
        if r.method == "selected":
            assert r.checkpoint == f"step_{selected.loc[r.target,r.seed]}.pt"
        values = np.array([e["score"] for e in episodes])
        launch_scores.setdefault(r.method, []).append(values)
    stats = []
    for name, block in scores.groupby("method"):
        n = 1 if name.endswith("frozen") else 3
        assert set(block.target) == set(TARGETS) and len(block) == len(TARGETS) * n
        assert set(block.seed) == set(range(n))
        # The same launch is used on every target and seed. Reduce it to one paired unit.
        returns = np.mean(launch_scores[name], axis=0)
        stats.append(
            dict(
                method=name,
                score=block.score.mean(),
                seed_sd=block.groupby("seed").score.mean().std(),
                launch_se=returns.std(ddof=1) / np.sqrt(len(returns)),
                length=block.length.mean(),
                contact_steps=block.contacts.mean(),
            )
        )
    aggregate = pd.DataFrame(stats).set_index("method")
    aggregate.to_csv(root / "confirmation_statistics.csv")
    print("Fresh 1,000-launch test set")
    print(aggregate.round(3).to_string())
    wide = scores.pivot(index=["target", "seed"], columns="method", values="score")
    wide = wide.rename(columns={"direct_1m": "test_1m", "direct_2m": "test_2m", "selected": "test_selected"})
    assert wide.shape == (15, 9)
    wide.groupby("target").test_2m.agg(["mean", "std", "min", "max"]).to_csv(root / "oracle_by_target.csv")
    plot(root, wide.reset_index(), val, confirm=True)


def plot(root, df, val, confirm=False):
    """Keep the fixed test scores separate from the validation curves."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, muted, grid = "#163048", "#53697C", "#DDE5EB"
    colors = ["#2464A8", "#008378", "#B56016", "#8946A3", "#B43F5C"]
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "axes.labelcolor": muted,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )
    fig = plt.figure(figsize=(14, 6.8))
    fig.text(0.055, 0.91, "S2 juggling   /   TD3 trained directly on each target", fontsize=20, weight="bold")
    fig.text(
        0.055,
        0.85,
        "Three independent training seeds per environment   ·   Mean episode return   ·   Up to 250 steps per launch",
        fontsize=12,
        color=muted,
    )
    fig.text(0.055, 0.75, "Learning curves", weight="bold", fontsize=13)
    fig.text(0.055, 0.703, "24 validation launches per checkpoint", color=muted)
    ax = fig.add_axes([0.075, 0.196, 0.434, 0.45])
    curve = val.groupby(["target", "step"]).validation.mean().unstack("target")
    for t, col in zip(TARGETS, colors, strict=True):
        ax.plot(curve.index / 1e6, curve[t], color=col, linewidth=2.1, label=t)
    ax.set_xlim(0.1, 2)
    ax.set_xticks([0.1, 0.5, 1, 1.5, 2], ["100k", "500k", "1M", "1.5M", "2M"])
    ax.set_ylim(0, min(250, curve.to_numpy().max() * 1.13))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis="y", color=grid)
    ax.tick_params(length=0, pad=7)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=5,
        frameon=False,
        handlelength=1.3,
        columnspacing=1,
        handletextpad=0.4,
        fontsize=10,
    )

    fig.text(0.565, 0.75, "Held-out returns", weight="bold", fontsize=13)
    fig.text(
        0.565,
        0.703,
        "1,000 fresh test launches per policy" if confirm else "100 test launches per policy",
        color=muted,
    )
    cols = [0.709, 0.815, 0.916]
    for x, name in zip(cols, ("1M", "2M", "Selected"), strict=True):
        fig.text(x, 0.615, name, ha="center", weight="bold")
    for i, (t, col) in enumerate(zip([*TARGETS, "Mean"], [*colors, ink], strict=True)):
        y = 0.547 - i * 0.068
        group = df if t == "Mean" else df[df.target == t]
        if t == "Mean":
            fig.add_artist(
                plt.Line2D([0.565, 0.964], [y + 0.047, y + 0.047], color=grid, transform=fig.transFigure)
            )
        fig.text(0.565, y, t, color=col, weight="bold")
        for x, k in zip(cols, ("test_1m", "test_2m", "test_selected"), strict=True):
            fig.text(
                x,
                y,
                f"{group[k].mean():.1f}",
                ha="center",
                weight="bold" if k == "test_2m" or t == "Mean" else "normal",
            )
    fig.text(
        0.055,
        0.045,
        "The 1M and 2M columns use fixed training budgets. The selected checkpoint maximized validation return for that target and seed.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(root / ("oracle_1000.png" if confirm else "oracle.png"), dpi=155)
    plt.close(fig)


def summarize(root, transfer=None, audit=False, partial=False):
    if audit:
        import torch

        torch.set_num_threads(1)
    data, curves = [], []
    for p in sorted((root / "targets").glob("*/result.json")):
        record, curve = read_run(p, audit)
        data.append(record)
        curves.extend(curve)
    expected = {(t, s) for t in TARGETS for s in range(3)}
    grid = {(r["target"], r["seed"]) for r in data}
    assert grid <= expected and len(grid) == len(data)
    if not partial:
        assert grid == expected, sorted(expected - grid)
    if not data:
        print("No completed trials yet.")
        return
    df = pd.DataFrame(data)
    val = pd.DataFrame(curves)
    fields = [
        "matched_34k",
        "test_1m",
        "test_2m",
        "test_selected",
        "matched_2m",
        "length_2m",
        "contacts_2m",
        "full_length_2m",
    ]
    by_target = df.groupby("target")[fields].agg(["mean", "std"])
    by_target.columns = ["_".join(k) for k in by_target.columns]
    print("Completed", len(df))
    print(by_target.iloc[:, :8].round(2).to_string())
    print("Means by training seed")
    print(df.groupby("seed")[fields].mean().round(2).to_string())
    print("Mean across runs")
    print(df[fields].mean().round(3).to_string())
    if partial:
        return
    df.to_csv(root / "runs.csv", index=False)
    by_target.to_csv(root / "by_target.csv")
    val.to_csv(root / "learning_curves.csv", index=False)
    if transfer:
        comp = paired(df, transfer)
        comp.to_csv(root / "matched.csv")
        print("Matched ten-launch means")
        print(comp.mean().round(2).to_string())
    if (root / "controls.csv").exists():
        common_test(root, df)
    if (root / "confirmation_runs.csv").exists():
        confirmation(root, df, val)
    plot(root, df, val)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--audit", action="store_true")
    p.add_argument("--partial", action="store_true")
    p.add_argument("--transfer", type=Path)
    summarize(**vars(p.parse_args()))
