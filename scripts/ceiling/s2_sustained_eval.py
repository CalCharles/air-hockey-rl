"""Evaluate the historical TD3 oracle on its own fixed physics with the real-plant delay.

A 250-step episode lasts 12.5 seconds. The 10k protocol uses the original
100 held-out starts. Counts use incoming impacts and center crossings.
"""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random

import numpy as np
import torch

from scripts.goal_conditioned_rl.crl_env import make_env
from scripts.rma.bundle import load_phase1
from scripts.rma.evaluate import HistoryAgent
from .s2_sustained import PHYSICS, NOMINAL, load, session, write_json, validate_effective

# Count, starting reset seed and chunk size. The validation set is never a test set.
SETS = {250: (1000, 9_000_000, 25), 10_000: (100, 1_000_000, 1)}
VALIDATION = {250: (32, 10_000, 4)}


def eval_config(target, cap):
    cfg = load(NOMINAL)["air_hockey"]
    cfg["max_timesteps"] = cap + 1
    if target != "proxy":
        cfg["simulator_params"].update(PHYSICS[target])
    assert not cfg.get("domain_random") and cfg["simulator"] == "box2d"
    return cfg


@lru_cache(maxsize=4)
def get_agent(directory):
    bundle = load_phase1(str(directory))
    assert bundle["mode"] == "history" and bundle["meta"]["history_len"] == 50
    return HistoryAgent(bundle["actor"])


def episode(agent, cfg, launch, cap, save=None):
    """The action queue delays the command. The actor remembers its own undelayed output."""
    random.seed(launch)
    np.random.seed(launch)
    torch.manual_seed(launch)
    env = make_env(cfg, launch, action_latency=2)
    try:
        obs, _ = env.reset(seed=launch)
        agent.reset(obs)
        sim = env.simulator
        assert sim.time_frequency == 20 and len(sim.pucks) == 1
        pad = sim.paddles["paddle_ego"].position
        puck = next(iter(sim.pucks.values())).position
        last = np.zeros(2, dtype=np.float32)
        hits = sent = contacts = 0
        pending = False
        reward = 0.0
        y = puck.y
        reason = "timeout"
        if save:
            poses = [(pad.x, pad.y, puck.x, puck.y)]
            events = [(0, 0, 0)]
        for k in range(1, cap + 1):
            last = agent.act(obs, last)
            obs, r, term, trunc, info = env.step(last.copy())
            reward += float(r)
            contact = bool(info["paddle_puck_collision_count"])
            impacts = 0
            if contact:
                contacts += 1
                total = sum(s["count"] for s in sim.collision_listener._episode_stats["paddle"].values())
                impacts = total - hits
                assert impacts >= 0
                hits = total
                pending |= impacts > 0
            crossing = pending and y < 0 <= puck.y
            if crossing:
                sent += 1
                pending = False
            y = puck.y
            if save:
                poses.append((pad.x, pad.y, puck.x, puck.y))
                events.append((impacts, int(contact), int(crossing)))
            if term or trunc:
                reason = "+".join(info["episode_end_reasons"])
                assert reason and "max_timesteps" not in reason
                break
        assert hits == sum(s["count"] for s in sim.get_episode_collision_stats()["paddle"].values())
        assert sent <= hits and (k == cap or reason != "timeout")
        if save:
            with save.open("wb") as f:
                np.savez_compressed(
                    f, poses=np.asarray(poses, np.float32), events=np.asarray(events, np.int16), end=reason
                )
        return dict(
            launch=launch,
            cap=cap,
            steps=k,
            seconds=k / 20,
            hits=hits,
            sent_back=sent,
            contact_steps=contacts,
            end=reason,
            reward=reward,
        )
    finally:
        env.close()


def piece(task):
    policy, target, cap, first, idx, count, out = task
    file = out / f"{cap}_{idx:04d}.json"
    if file.exists():
        return json.loads(file.read_text())
    cfg = eval_config(target, cap)
    agent = get_agent(policy)
    rows = []
    for j in range(idx, idx + count):
        save = out / f"clip_{j}.npz" if cap == 250 and j < 3 else None
        rows.append(episode(agent, cfg, first + j, cap, save))
    write_json(file, rows)
    return rows


def summary(rows):
    values = lambda name: np.array([e[name] for e in rows])
    limit = values("end") == "timeout"
    return dict(
        episodes=len(rows),
        timeouts=int(limit.sum()),
        timeout_pct=100 * float(limit.mean()),
        hits_mean=float(values("hits").mean()),
        hits_median=float(np.median(values("hits"))),
        sent_back_mean=float(values("sent_back").mean()),
        sent_back_median=float(np.median(values("sent_back"))),
        two_returns_pct=100 * float((values("sent_back") >= 2).mean()),
        no_hit_pct=100 * float((values("hits") == 0).mean()),
        seconds_median=float(np.median(values("seconds"))),
        steps_mean=float(values("steps").mean()),
        reward_mean=float(values("reward").mean()),
        loss_on_last=int((~limit & (values("cap") == values("steps"))).sum()),
    )


def evaluate(target, policies, out, workers, protocol=SETS):
    out.mkdir(parents=True, exist_ok=True)
    results = []
    with mp.get_context("fork").Pool(workers) as pool:
        for tag, path in policies.items():
            digest = hashlib.sha256((path / "model.pth").read_bytes()).hexdigest()
            store = out / tag / digest
            store.mkdir(exist_ok=True, parents=True)
            for cap, (n, first, chunk) in protocol.items():
                tasks = [(path, target, cap, first, i, min(chunk, n - i), store) for i in range(0, n, chunk)]
                rows = [e for group in pool.imap(piece, tasks) for e in group]
                assert [e["launch"] for e in rows] == list(range(first, first + n))
                assert all(e["cap"] == cap for e in rows)
                with (out / tag / f"episodes_{cap}.csv").open("w", newline="") as f:
                    output = csv.DictWriter(f, fieldnames=list(rows[0]))
                    output.writeheader()
                    output.writerows(rows)
                record = dict(target=target, policy=tag, sha256=digest, cap=cap, first=first, **summary(rows))
                print(json.dumps(record), flush=True)
                results.append(record)
    write_json(out / "results.json", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", choices=(*PHYSICS, "proxy"), required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seed", type=int, choices=range(5), required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--validation-step", type=int, help="Preview on 32 non-test starts without changing selection"
    )
    args = p.parse_args()
    torch.set_num_threads(1)
    job = session(args.root, args.target, args.seed)
    run = job / "train"
    validate_effective(run, args.target, args.seed)
    if args.validation_step:
        step = args.validation_step
        evaluate(
            args.target,
            {str(step): run / f"checkpoint_{step}"},
            job / "validation" / str(step),
            args.workers,
            VALIDATION,
        )
        return
    selection = json.loads((job / "selection.json").read_text())
    policies = {
        "swa": job / selection["swa"],
        "raw": job / selection["raw"],
        "raw_2m": run / "checkpoint_2000000",
    }
    evaluate(args.target, policies, job / "evaluation", args.workers)


if __name__ == "__main__":
    main()
