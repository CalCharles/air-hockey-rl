"""Evaluate one frozen or adapted policy on independent, matched S2 launches.

    python -m scripts.goal_conditioned_rl.s2_routes_eval --checkpoint policy.pt \
        --target s2_0 --first 12000000 --count 256 --workers 4 --out episodes.csv

Each launch has its own Box2D environment, observation history and command queue.
Use the same batch size for each comparison. Set --batch-size 1 for the exact
single-observation inference path. Batched floating-point kernels can round
differently. The policy sees only the observation and issued command history.
"""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import torch

from .crl_env import REPO, StateBuilder, load_sim_config, make_env, state_dim

SPLIT = json.loads((REPO / "configs/crl/sim2sim/targets.json").read_text())
CHECK = json.loads((REPO / "configs/crl/sim2sim/s2_routes_check.json").read_text())
TARGETS = {**SPLIT["settings"]["s2"]["targets"], **CHECK["targets"]}
HISTORY = 50


def eval_config(target, cap):
    # A terminal loss exactly at the evaluation horizon must remain a loss.
    cfg = load_sim_config(max_timesteps=cap + 1)
    params = cfg["simulator_params"]
    noisy = SPLIT["sims"]["noisy"]
    params.update(noisy["sim_overrides"])
    if target != "proxy":
        params.update(TARGETS[target])
    assert cfg["simulator"] == "box2d" and not cfg.get("domain_random")
    assert cfg["task"] == "puck_juggle_upper_half_reward"
    assert noisy["action_latency"] == 2 and not params["enable_action_delay"]
    return cfg


def _episode(cfg, launch, cap, trace=None):
    """Yield each policy input and receive its two-component command."""
    with closing(make_env(cfg, launch, action_latency=2)) as env:
        obs, _ = env.reset(seed=launch)
        history = StateBuilder(history_len=HISTORY, privileged=False)
        history.reset(env, obs)
        initial_obs = hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes()).hexdigest()
        sim = env.simulator
        assert sim.time_frequency == 20 and len(sim.pucks) == 1
        puck = next(iter(sim.pucks.values())).position
        y = puck.y
        hits = returns = contacts = 0
        pending = False
        score = 0.0
        if trace is not None:
            pad = sim.paddles["paddle_ego"].position
            trace.append((pad.x, pad.y, puck.x, puck.y, hits, returns, score))
        end = "timeout"
        commands = np.zeros((cap + 1, 2), np.float32)
        for step in range(1, cap + 1):
            commands[step] = yield history.state(env, obs, commands[step - 1])
            history.push(obs, commands[step])
            obs, reward, term, trunc, info = env.step(commands[step])
            score += float(reward)

            # A single impact can generate multiple contact frames. Credit a
            # crossing to the opponent's half only after a new physical impact.
            if info["paddle_puck_collision_count"]:
                contacts += 1
                total = sum(s["count"] for s in sim.collision_listener._episode_stats["paddle"].values())
                assert total >= hits
                pending |= total > hits
                hits = total
            if pending and y < 0 <= puck.y:
                returns += 1
                pending = False
            y = puck.y
            if trace is not None:
                trace.append((pad.x, pad.y, puck.x, puck.y, hits, returns, score))
            if term or trunc:
                end = "+".join(info["episode_end_reasons"])
                assert end and "max_timesteps" not in end
                break
        assert hits == sum(s["count"] for s in sim.get_episode_collision_stats()["paddle"].values())
        assert returns <= hits and 0 <= score <= step
        issued = commands[1 : step + 1]
        return {
            "launch": launch,
            "steps": step,
            "score": score,
            "hits": hits,
            "returns": returns,
            "timeout": int(end == "timeout"),
            "end": end,
            "contact_steps": contacts,
            # Means over both action components. Include a_1 - 0 at reset.
            "action_abs": float(np.abs(issued).mean()),
            "action_delta": float(np.abs(issued - commands[:step]).mean()),
            "saturation": float((np.abs(issued) >= 0.99).mean()),
            "initial_obs_sha256": initial_obs,
        }


@torch.inference_mode()
def play(policy, cfg, launches, cap, batch_size, trace=None):
    """Refill finished lanes and pad the final batch to a fixed inference shape."""
    if trace is not None and (len(launches) != 1 or trace):
        raise ValueError("Pose recording requires one launch and an empty trace")
    seeds = iter(launches)
    states = np.zeros((batch_size, state_dim(HISTORY)), np.float32)
    inputs = torch.from_numpy(states)
    active = {}
    rows = []

    def start(i):
        launch = next(seeds, None)
        if launch is None:
            states[i].fill(0)
            active.pop(i, None)
        else:
            active[i] = _episode(cfg, launch, cap, trace)
            states[i] = next(active[i])

    try:
        for i in range(batch_size):
            start(i)
        while active:
            actions = policy.get_action(inputs).numpy()
            if actions.shape != (batch_size, 2) or not np.all(np.abs(actions) <= 1.0):
                raise ValueError("Expected finite batched actions in [-1, 1]")
            for i in list(active):
                try:
                    states[i] = active[i].send(actions[i])
                except StopIteration as done:
                    rows.append(done.value)
                    start(i)
    finally:
        for episode in active.values():
            episode.close()
    return rows


def _init_worker(policy):
    # Fork shares the read-only CPU weights without serializing a model per task.
    global _policy
    _policy = policy


def _worker(job):
    return play(_policy, *job)


def evaluate(checkpoint, target, first, count, workers, out, cap=250, batch_size=1):
    """Run the entire comparison cell before atomically publishing its CSV."""
    from .s2_routes import load_policy

    if min(count, cap, batch_size, workers) < 1 or first < 0:
        raise ValueError("Need positive count, cap, batch size, workers and nonnegative launch seeds")
    torch.set_num_threads(1)
    checkpoint = Path(checkpoint)
    out = Path(out)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    policy = load_policy(checkpoint).cpu().eval()
    cfg = eval_config(target, cap)
    workers = min(count, workers)
    seeds = range(first, first + count)
    if workers == 1:
        rows = play(policy, cfg, seeds, cap, batch_size)
    else:
        jobs = [(cfg, seeds[i::workers], cap, batch_size) for i in range(workers)]
        with mp.get_context("fork").Pool(workers, initializer=_init_worker, initargs=(policy,)) as pool:
            rows = [row for part in pool.map(_worker, jobs) for row in part]
    rows.sort(key=lambda row: row["launch"])
    assert [r["launch"] for r in rows] == list(seeds)
    for row in rows:
        row.update(target=target, cap=cap, batch_size=batch_size, checkpoint_sha256=digest)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=out.parent, newline="", delete=False) as f:
            tmp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target", choices=(*TARGETS, "proxy"), required=True)
    parser.add_argument("--first", type=int, default=12_000_000)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--cap", type=int, default=250)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = evaluate(**vars(args))
    metrics = ("score", "steps", "hits", "returns", "timeout", "saturation")
    means = {key: float(np.mean([row[key] for row in rows])) for key in metrics}
    print(json.dumps({"target": args.target, "count": len(rows), "out": str(args.out), "means": means}))


if __name__ == "__main__":
    main()
