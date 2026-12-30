"""Audit a completed S2 routes campaign and rebuild its CSVs and figure.

Run on the persistent merged archive with --root PATH. Set --sets s2 proxy to
inspect the original campaign before the independent dynamics check finishes.
Only final actor evaluations enter the headline results. A predictor-only
checkpoint and a uniform mixture over tuning candidates are separate controls.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = {"s2": [f"s2_{i}" for i in range(5)], "proxy": ["proxy"], "new": [f"new_{i}" for i in range(5)]}
ROUTES = ["goal", "residual", "hybrid"]
METRICS = [
    "score",
    "steps",
    "hits",
    "returns",
    "two_returns",
    "timeout",
    "no_hit",
    "action_delta",
    "saturation",
]


def matrix(split):
    arms = {"primary": ["frozen"], "calibrate": ROUTES + ["tracker"], "forecast": ROUTES}
    if split != "new":
        arms.update(
            neural=ROUTES + ["collector", "scratch", "full"],
            affine=ROUTES + ["direct"],
            lead=["lead"],
            leadstrike=["lead"],
        )
    if split == "new":
        arms["affine"] = ["direct"]
    if split == "s2":
        arms.update(project=ROUTES, strike=["strike"], strike_track=["strike"])
    for group, methods in arms.items():
        for method in methods:
            for seed in range(1 if group == "primary" else 3):
                yield group, method, seed


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_training(folder, target, method, seed, base_hash, warm_hashes):
    run = read(folder / "result.json")
    cfg = run["config"]
    group = folder.parent.name
    assert cfg == read(folder / "config.json")
    assert (cfg["target"], cfg["method"], cfg["seed"], cfg["group"]) == (target, method, seed, group)
    assert cfg["steps"] == 40_000
    no_actor = method in ("tracker", "direct") or group == "strike_track"
    assert cfg["base_sha256"] == (None if no_actor else base_hash)
    assert sha(folder / "final.pt") == run["final_sha256"]
    episodes = run["episodes"]
    assert sum(e["steps"] for e in episodes) == cfg["steps"]
    assert all(0 <= e["score"] <= e["steps"] <= 250 for e in episodes)
    assert len({e["seed"] for e in episodes}) == len(episodes)
    assert all(not 12_000_000 <= e["seed"] < 16_000_000 for e in episodes)
    if cfg.get("warm"):
        assert sum(e["steps"] for e in episodes if e.get("warm")) == 5_000
    if group == "neural":
        if method != "scratch":
            assert warm_hashes.setdefault((target, seed), run["warm_hash"]) == run["warm_hash"]
        if target.startswith("s2"):
            prior = folder.parents[1] / "primary" / folder.name
            old = read(prior / "result.json")
            assert old["episodes"] == episodes[: len(old["episodes"])]
            assert old["warm_hash"] == run["warm_hash"]
            assert sum(e["steps"] for e in old["episodes"]) == 34_000
            assert sha(prior / "final.pt") == old["final_sha256"]
    if group == "calibrate":
        # Recompute each pruning decision using only uncensored in-budget rewards.
        assert len(cfg["candidates"]) == 12 and cfg["radius"] == 0.15
        active = list(range(12))
        for stage, size in zip(run["checkpoints"], [6, 3, 2, 1], strict=True):
            scores = {
                k: [
                    row["score"]
                    for row in episodes
                    if row["candidate"] == k and row["t"] <= stage["step"] and not row["cut"]
                ]
                for k in active
            }
            assert all(len(v) == stage["counts"][str(k)] for k, v in scores.items())
            assert all(np.mean(v) == stage["mean"][str(k)] for k, v in scores.items())
            active = sorted(active, key=lambda k: (-np.mean(scores[k]), k))[:size]
            assert stage["survivors"] == active and stage["winner"] == active[0]
        assert active == [run["winner"]] and stage["step"] == 40_000
    return run


def read_episodes(file, target, digest, first, count, initial, cap=250):
    df = pd.read_csv(file)
    assert np.array_equal(df.launch, np.arange(first, first + count)), file
    assert (df.target == target).all() and (df.checkpoint_sha256 == digest).all(), file
    assert (df.cap == cap).all() and (df.batch_size == 1).all()
    assert df.steps.between(1, cap).all() and df.score.between(0, df.steps).all()
    assert (df.hits >= df.returns).all() and (df.timeout == (df.end == "timeout")).all()
    starts = df.initial_obs_sha256.tolist()
    assert initial.setdefault((target, first), starts) == starts, file
    df["two_returns"] = (df.returns >= 2).astype(float)
    df["no_hit"] = (df.hits == 0).astype(float)
    return df


def summarize(frame, keys, metrics):
    """First equally weight the targets within a seed, then estimate seed variation."""
    by_seed = frame.groupby([*keys, "seed"])[metrics].mean()
    by = by_seed.groupby(keys)
    return pd.concat(
        [by.size().rename("n_seeds"), by.mean(), by.std(ddof=1).add_suffix("_sd")], axis=1
    ).reset_index()


def collect(root, splits):
    base_hash = sha(root / "base.pt")
    assert read(root / "experiment/base.json")["base_sha256"] == base_hash
    initial, warm_hashes, scores, calibration, records, validation = {}, {}, {}, {}, [], []
    for split in splits:
        first, count = (14_000_000, 256) if split == "new" else (13_000_000, 512)
        for target in SPLITS[split]:
            for group, method, seed in matrix(split):
                folder = root / "runs" / group / f"{target}_{method}_{seed}"
                frozen = method == "frozen"
                run = {} if frozen else audit_training(folder, target, method, seed, base_hash, warm_hashes)
                actor_hash = base_hash if frozen else run["final_sha256"]
                key = "frozen" if frozen else f"{group}/{method}"
                common = {"split": split, "target": target, "seed": seed}
                if split != "new":
                    frame = read_episodes(
                        folder / "validation.csv", target, actor_hash, 12_000_000, 96, initial
                    )
                    validation.append(dict(common, arm=key, score=frame.score.mean()))
                    if group == "neural" and split == "s2":
                        old = root / "runs" / "primary" / folder.name
                        frame = read_episodes(
                            old / "validation.csv", target, sha(old / "final.pt"), 12_000_000, 96, initial
                        )
                        validation.append(dict(common, arm=f"34k/{method}", score=frame.score.mean()))
                files = [(key, "test", actor_hash, 0 if frozen else 40_000)]
                if group == "forecast" and method == "goal":
                    files.append(("forecast/before", "before", sha(folder / "forecast.pt"), 5000))
                for arm, name, digest, budget in files:
                    frame = read_episodes(folder / (name + ".csv"), target, digest, first, count, initial)
                    scores[target, arm, seed] = frame.score.to_numpy()
                    records.append(
                        dict(
                            common,
                            arm=arm,
                            budget=budget,
                            launches=count,
                            winner=run.get("winner"),
                            host=run.get("host"),
                            checkpoint_sha256=digest,
                            **frame[METRICS].mean().to_dict(),
                        )
                    )
                    if group == "calibrate" and split != "new":
                        calibration[target, method, seed] = (run, frame.iloc[:128])
            print("Verified", target, flush=True)
    return pd.DataFrame(records), scores, calibration, pd.DataFrame(validation)


def contrasts(frame, scores):
    rows = []
    for split, subset in frame.groupby("split"):
        targets = SPLITS[split]
        arms = set(subset.arm)
        pairs = [(arm, "frozen") for arm in sorted(arms - {"frozen"})]
        pairs += [
            ("calibrate/hybrid", "calibrate/goal"),
            ("calibrate/hybrid", "calibrate/residual"),
            ("calibrate/hybrid", "calibrate/tracker"),
            ("forecast/hybrid", "forecast/before"),
            ("forecast/hybrid", "forecast/goal"),
            ("forecast/hybrid", "forecast/residual"),
            ("forecast/hybrid", "affine/hybrid"),
            ("forecast/hybrid", "affine/direct"),
            ("forecast/hybrid", "lead/lead"),
            ("calibrate/hybrid", "forecast/hybrid"),
            ("neural/collector", "neural/scratch"),
        ]
        for a, b in pairs:
            if a not in arms or b not in arms:
                continue
            # Reuse a given launch index across targets, seeds and arms as one block.
            diffs = np.array(
                [
                    [scores[t, a, s] - scores[t, b, 0 if b == "frozen" else s] for t in targets]
                    for s in range(3)
                ]
            )
            cell = diffs.mean(2)
            launch = diffs.mean((0, 1))
            se = launch.std(ddof=1) / np.sqrt(len(launch))
            rows.append(
                {
                    "split": split,
                    "arm": a,
                    "reference": b,
                    "change": cell.mean(),
                    "seed_sd": cell.mean(1).std(ddof=1),
                    "wins": int((cell > 0).sum()),
                    "ties": int((cell == 0).sum()),
                    "pairs": cell.size,
                    "target_wins": int((cell.mean(0) > 0).sum()),
                    "targets": len(targets),
                    "launch_se": se,
                }
            )
    return pd.DataFrame(rows)


def ablate(root, calibration):
    """Integrate the uniform unselected prior exactly. Recheck selected trajectories."""
    population, diagnostics = [], []
    for t, m in sorted({(t, m) for t, m, _ in calibration}):
        models = []
        for i in range(12):
            path = root / "runs" / "ablation" / f"{t}_{m}_{i}" / "population.csv"
            frame = pd.read_csv(path)
            assert (frame.target == t).all() and (frame.method == m).all() and (frame.candidate == i).all()
            ref = calibration[t, m, 0][1]
            for key in ("launch", "initial_obs_sha256"):
                assert frame[key].equals(ref[key])
            models.append(frame)
            population.append(
                {
                    "target": t,
                    "method": m,
                    "candidate": i,
                    "score": frame.score.mean(),
                    "two_returns": (frame.returns >= 2).mean(),
                }
            )
        uniform = np.mean([f.score.mean() for f in models])
        for seed in range(3):
            run, observed = calibration[t, m, seed]
            chosen = models[run["winner"]]
            for k in ("steps", "score", "hits", "returns", "timeout", "end", "contact_steps"):
                assert chosen[k].equals(observed[k]), (t, m, seed, k)
            steps = chosen.steps.sum()
            extras = {}
            if m != "tracker":
                extras = {
                    "off_center": chosen.off_center.sum() / steps,
                    "switches": chosen.switches.sum() / (steps - len(chosen)),
                    "correction_abs": chosen.correction_abs.sum() / (2 * steps),
                    "discrepancy_abs": chosen.discrepancy_abs.sum() / (2 * steps),
                    "beyond_radius": chosen.beyond_radius.sum() / steps,
                }
            diagnostics.append(
                dict(
                    split="proxy" if t == "proxy" else "s2",
                    target=t,
                    seed=seed,
                    method=m,
                    uniform=uniform,
                    selected=chosen.score.mean(),
                    change=chosen.score.mean() - uniform,
                    **{
                        f"round{j + 1}": models[c["winner"]].score.mean()
                        for j, c in enumerate(run["checkpoints"])
                    },
                    **extras,
                )
            )
    return pd.DataFrame(diagnostics), pd.DataFrame(population)


def longer(root, records):
    long, initial = [], {}
    for row in records.itertuples():
        if row.split == "new" or (row.arm != "frozen" and not row.arm.startswith("calibrate/")):
            continue
        group, name = ("primary", "frozen") if row.arm == "frozen" else row.arm.split("/")
        path = root / "runs" / group / f"{row.target}_{name}_{row.seed}" / "long.csv"
        df = read_episodes(path, row.target, row.checkpoint_sha256, 15_000_000, 128, initial, cap=1000)
        long.append(
            dict(
                split=row.split,
                target=row.target,
                arm=row.arm,
                seed=row.seed,
                survive250=(df.steps > 250).mean(),
                survive500=(df.steps > 500).mean(),
                **df[METRICS].mean().to_dict(),
            )
        )
    return pd.DataFrame(long)


def verify_video(root):
    """Validate the rendered launches against the main, unrecorded episodes."""
    video = read(root / "comparison.json")
    assert len(video["rows"]) == 24 and video["fps"] == 20
    for row in video["rows"]:
        path = root / row["checkpoint"]
        assert row["checkpoint_sha256"] == sha(path)
        t = row["target"]
        folder = root / "runs/primary" / f"{t}_frozen_0" if row["method"] == "frozen" else path.parent
        with (folder / "test.csv").open() as stream:
            record = next(r for r in csv.DictReader(stream) if int(r["launch"]) == row["launch"])
        for k, v in record.items():
            assert str(row[k]) == v, (t, row["method"], k, v, row[k])
    assert video["frames"] == sum(r["scene_frames"] for r in video["rows"] if r["method"] == "frozen")


def plot(summary, out, splits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    ink, muted = "#172942", "#53677F"
    base, lead, calibrated, control = "#8898A9", "#4372BD", "#07806E", "#C66B28"
    labels = [
        ("frozen", "Frozen center", base, 0),
        ("forecast/before", "Predict delay only · 5k", base, 1),
        ("forecast/goal", "Forecast + goals", lead, 3),
        ("forecast/residual", "Forecast + residual", lead, 4),
        ("forecast/hybrid", "Forecast + both", lead, 5),
        ("affine/direct", "Direct search · no CRL", control, 6),
        ("calibrate/goal", "Goal selection", calibrated, 8),
        ("calibrate/residual", "Action residual", calibrated, 9),
        ("calibrate/hybrid", "Goal + residual", calibrated, 10),
        ("calibrate/tracker", "Direct steering · no CRL", control, 11),
    ]
    names = {"s2": "Five S2 targets", "proxy": "Calibrated simulator", "new": "Five fresh targets"}
    sets = [s for s in ["s2", "new", "proxy"] if s in splits]
    fig, axs = plt.subplots(1, len(sets), figsize=(4.2 * len(sets) + 3, 7.6), squeeze=False)
    fig.subplots_adjust(left=2.73 / fig.get_figwidth(), right=0.979, top=0.795, bottom=0.145, wspace=0.125)
    fig.text(0.032, 0.935, "Juggling after target adaptation", size=22, weight="bold", color=ink)
    fig.text(
        0.032,
        0.886,
        "Mean steps with the puck on the far half of the table, out of 250 per launch. Higher is better.",
        size=12,
        color=muted,
    )
    for j, (split, ax) in enumerate(zip(sets, axs.flat, strict=True)):
        by = summary.loc[summary.split == split].set_index("arm")
        ax.set_title(names[split], color=ink, fontsize=13, weight="bold", loc="left", pad=12)
        ax.set_xlim(0, 110)
        ax.set_ylim(11.65, -0.68)
        ax.set_yticks([])
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.tick_params(length=0, colors=muted, labelsize=10)
        ax.grid(axis="x", lw=0.75, color="#DFE7F1", zorder=0)
        ax.spines[:].set_visible(False)
        for y in (2, 7):
            ax.axhline(y, color="#D5E0EB", lw=0.8, zorder=0)
        for key, name, color, y in labels:
            row = by.loc[key]
            x, sd = row.score, row.score_sd if row.n_seeds > 1 else 0
            ax.barh(y, x, color=color, height=0.56, zorder=2, linewidth=0)
            if sd > 0:
                ax.errorbar(x, y, xerr=sd, capsize=3.3, ecolor=ink, lw=1.35, zorder=3)
            ax.text(x + sd + 2, y, f"{x:.1f}", size=10.4, va="center", color=ink, weight="bold")
            if j == 0:
                ax.text(-3.8, y, name, ha="right", va="center", size=11, color=ink)
        if j == 0:
            ax.text(-3.8, 2, "Policy search", color=lead, ha="right", va="center", size=11.5, weight="bold")
            ax.text(
                -3.8,
                7,
                "Steering rule + search",
                color=calibrated,
                ha="right",
                va="center",
                size=11.5,
                weight="bold",
            )
    fig.text(
        0.032,
        0.045,
        "40,000 training steps per adaptation. Whiskers show ±1 SD across three adaptation seeds. "
        "The frozen policy is evaluated once per target.",
        color=muted,
        size=10.7,
    )
    fig.savefig(out / "routes.png", dpi=150, facecolor="white")
    plt.close(fig)


def build(root, out, splits):
    records, scores, calibration, validation = collect(root, splits)
    out.mkdir(parents=True, exist_ok=True)

    def write(frame, name):
        frame.to_csv(out / (name + ".csv"), index=False, float_format="%.7f")

    summary = summarize(records, ["split", "arm"], METRICS)
    write(records, "runs")
    write(summary, "summary")
    write(summarize(records, ["split", "target", "arm"], METRICS), "by_target")
    write(contrasts(records, scores), "contrasts")
    if calibration:
        write(summarize(validation, ["split", "arm"], ["score"]), "validation")
        long = longer(root, records)
        write(long, "long_runs")
        write(summarize(long, ["split", "arm"], METRICS + ["survive250", "survive500"]), "long")
        diag, population = ablate(root, calibration)
        write(population, "population")
        write(diag, "selection_runs")
        write(summarize(diag, ["split", "method"], diag.columns[4:].tolist()), "selection")
        if set(splits) >= {"s2", "proxy"} and (root / "comparison.json").exists():
            verify_video(root)
    plot(summary, out, splits)
    audit = {
        "splits": splits,
        "adaptations": int((records.budget == 40_000).sum()),
        "training_steps": int((records.budget == 40_000).sum() * 40_000),
        "evaluation_cells": len(records),
        "evaluation_episodes": int(records.launches.sum()),
        "screening_episodes": int(len(validation) * 96),
        "long_episodes": len(long) * 128 if calibration else 0,
        "population_episodes": len(population) * 128 if calibration else 0,
    }
    print(audit)
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--sets", nargs="+", choices=SPLITS, default=list(SPLITS))
    args = parser.parse_args()
    build(args.root, args.out or args.root / "analysis", args.sets)
