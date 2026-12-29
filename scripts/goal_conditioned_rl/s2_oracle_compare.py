"""Evaluate saved S2 baselines on the oracle's common test set. No model training.

All expanded scores are separate simulation diagnostics. Original 10-episode
evaluations and interaction budgets stay in the original experiment records.
"""

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .s2_online import CENTER, cfg_env, episode, load_actor
from .s2_oracle import TARGETS, TEST, mean, write_json

CONFIRM = list(range(9_000_000, 9_001_000))


def evaluate_saved(path, target, launches):
    policy = load_actor(path)
    env = cfg_env(TARGETS[target])
    episodes = []
    for s in launches:
        rows, contacts = episode(env, policy, s, 250, CENTER)
        episodes.append(dict(seed=s, steps=len(rows), score=float(rows[:, 34].sum()), contact_steps=contacts))
    return episodes


def score_saved(job):
    path, target, name, seed, out, expected = job
    episodes = evaluate_saved(path, target, TEST)
    matched = {r["seed"]: r for r in episodes}
    differences = sum(matched[r["seed"]] != r for r in expected)
    write_json(out / f"{target}_{name}_{seed}.json", episodes)
    return dict(
        target=target,
        method=name,
        seed=seed,
        score=mean(episodes),
        length=np.mean([e["steps"] for e in episodes]),
        contacts=np.mean([e["contact_steps"] for e in episodes]),
        original_episodes=len(expected),
        mismatches=differences,
    )


def jobs(root, previous, out):
    for t in TARGETS:
        for seed in range(3):
            trial = root / "targets" / f"{t}_s{seed}"
            yield (
                trial / "step_34000.pt",
                t,
                "direct_34k",
                seed,
                out,
                json.loads((trial / "budget.json").read_text()),
            )
            for arm, name in (("H", "td3_full"), ("G", "td3_actor"), ("B", "crl_weighted")):
                d = previous / "targets" / f"{t}_{arm}_{seed}"
                yield (
                    d / "trained.pt",
                    t,
                    name,
                    seed,
                    out,
                    json.loads((d / "result.json").read_text())["after"],
                )
        # Frozen controls each have one shared source checkpoint, independent of the adaptation seed.
        for arm, name, kind in (("H", "td3_frozen", "task"), ("B", "crl_frozen", "fit")):
            expected = []
            for seed in range(3):
                d = previous / "targets" / f"{t}_{arm}_{seed}"
                expected.extend(json.loads((d / "result.json").read_text())["before"])
            yield (previous / "source" / kind / "transfer.pt", t, name, 0, out, expected)


def confirm_saved(job):
    path, target, name, seed, out = job
    dst = out / f"{target}_{name}_{seed}.json"
    if dst.exists():
        episodes = json.loads(dst.read_text())
    else:
        episodes = evaluate_saved(path, target, CONFIRM)
        write_json(dst, episodes)
    assert [e["seed"] for e in episodes] == CONFIRM
    assert all(0 <= e["score"] <= e["steps"] <= 250 for e in episodes)
    return dict(
        target=target,
        method=name,
        seed=seed,
        checkpoint=path.name,
        score=mean(episodes),
        length=np.mean([e["steps"] for e in episodes]),
        contacts=np.mean([e["contact_steps"] for e in episodes]),
    )


def confirm_test(root, transfer, workers, partial):
    """Fresh, disjoint simulator launches with no fitting or checkpoint selection."""
    out = root / "confirmation"
    out.mkdir(exist_ok=True)
    work = [item[:5] for item in jobs(root, transfer, out)]
    for t in TARGETS:
        for seed in range(3):
            trial = root / "targets" / f"{t}_s{seed}"
            if not (trial / "result.json").exists() and partial:
                continue
            selected = json.loads((trial / "result.json").read_text())["selected"]
            for name, step in [("direct_1m", 1_000_000), ("direct_2m", 2_000_000), ("selected", selected)]:
                work.append((trial / f"step_{step}.pt", t, name, seed, out))
    with mp.get_context("fork").Pool(workers) as pool:
        results = []
        for item in pool.imap_unordered(confirm_saved, work):
            results.append(item)
            print(len(results), item["target"], item["method"], item["seed"], item["score"], flush=True)
    df = pd.DataFrame(results).sort_values(["target", "method", "seed"])
    print(df.groupby("method")[["score", "length", "contacts"]].mean().round(2))
    if partial:
        return
    assert len(df) == 115 and not df.duplicated(["target", "seed", "method"]).any()
    df.to_csv(root / "confirmation_runs.csv", index=False)
    table = df.pivot_table(index="target", columns="method", values="score")
    table.loc["mean"] = table.mean()
    table.to_csv(root / "confirmation.csv")


def compare(root, transfer, workers, confirm=False, partial=False):
    torch.set_num_threads(1)
    if confirm:
        return confirm_test(root, transfer, workers, partial)
    out = root / "controls"
    out.mkdir(exist_ok=True)
    with mp.get_context("fork").Pool(workers) as pool:
        results = []
        for item in pool.imap_unordered(score_saved, list(jobs(root, transfer, out))):
            results.append(item)
            print(
                len(results),
                item["target"],
                item["method"],
                item["seed"],
                item["score"],
                item["mismatches"],
                flush=True,
            )
    df = pd.DataFrame(results).sort_values(["target", "method", "seed"])
    assert len(df) == 70
    df.to_csv(root / "controls.csv", index=False)
    print(df.groupby("method")[["score", "length", "contacts"]].mean().round(2))
    print("Matching audit", df.original_episodes.sum(), "episodes,", df.mismatches.sum(), "differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--transfer", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--confirm", action="store_true", help="Score fixed policies on 1,000 fresh launches")
    parser.add_argument("--partial", action="store_true", help="Cache confirmation scores for completed runs")
    compare(**vars(parser.parse_args()))
