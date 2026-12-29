"""Reproduce the S2 oracle's matched launches, logging true poses, impacts and terminal flags.

Run prepare once, then replay with one or more shards. Only replay inputs (models,
reference records and the manifest) are needed on the CPU workers.
"""

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from .s2_online import S2, action, cfg_env, load_actor, policy_state, reset, task_actor

CAP = 250
HZ = 20
FIRST = 9_000_000
LABELS = {
    "initial": "Untrained TD3",
    "direct_34k": "TD3 · 34k",
    "direct_1m": "TD3 · 1M",
    "direct_2m": "TD3 · 2M",
    "selected": "TD3 · selected",
    "td3_frozen": "Source TD3",
    "td3_actor": "Actor transfer",
    "td3_full": "Full transfer",
    "crl_frozen": "Frozen CRL",
    "crl_weighted": "Tuned CRL",
}


def prepare(root, oracle, transfer):
    """Extract CPU actors only. Preserve the earlier episode records for exact matching."""
    out = root / "inputs"
    out.mkdir(exist_ok=True, parents=True)
    jobs = []
    paths = {}
    for row in csv.DictReader((oracle / "confirmation_runs.csv").open()):
        t, method, sd = row["target"], row["method"], int(row["seed"])
        group = f"{t}_{method}_{sd}"
        if method in {"crl_frozen", "td3_frozen"}:
            kind = "fit" if method == "crl_frozen" else "task"
            path = transfer / "source" / kind / "transfer.pt"
        elif method in {"td3_full", "td3_actor", "crl_weighted"}:
            arm = {"td3_full": "H", "td3_actor": "G", "crl_weighted": "B"}[method]
            path = transfer / "targets" / f"{t}_{arm}_{sd}" / "trained.pt"
        else:
            path = oracle / "targets" / f"{t}_s{sd}" / row["checkpoint"]
        if path not in paths:
            weights = torch.load(path, map_location="cpu", weights_only=True)
            paths[path] = group + ".pt"
            torch.save(dict(actor_type=weights["actor_type"], actor=weights["actor"]), out / paths[path])
        expected = json.loads((oracle / "confirmation" / (group + ".json")).read_text())
        assert [e["seed"] for e in expected] == list(range(FIRST, FIRST + 1000))
        np.save(
            out / (group + ".npy"),
            np.array([[e["steps"], e["contact_steps"], e["score"]] for e in expected], np.int32),
        )
        jobs.append(dict(target=t, seed=sd, method=method, file=paths[path], source=str(path)))
        if method == "direct_34k":
            # This is the random, deterministic actor before any gradient updates.
            torch.manual_seed(sd)
            net = task_actor()
            init = f"initial_{sd}.pt"
            torch.save(dict(actor_type=type(net).__name__, actor=net.state_dict()), out / init)
            jobs.append(
                dict(target=t, seed=sd, method="initial", file=init, source=f"torch.manual_seed({sd})")
            )
    assert len(jobs) == 130
    jobs.sort(key=lambda j: (j["method"], j["seed"], j["target"]))
    (out / "manifest.json").write_text(json.dumps(jobs, indent=2))


def rally(env, net, seed):
    x = reset(env, seed)
    sim = env.simulator
    assert sim.time_frequency == HZ and len(sim.pucks) == 1
    paddle = sim.paddles["paddle_ego"].position
    puck = next(iter(sim.pucks.values())).position
    poses = np.empty((CAP + 1, 4), np.float32)
    events = np.zeros((CAP + 1, 3), np.int16)
    poses[0] = paddle.x, paddle.y, puck.x, puck.y
    total_hits = 0
    pending = False
    reason = "timeout"
    rewards = 0
    for k in range(1, CAP + 1):
        a = action(net, x[None])[0]
        o, r, d, tr, info = env.step(a.copy())
        x = policy_state(o, a)
        poses[k] = paddle.x, paddle.y, puck.x, puck.y
        rewards += r
        if info["paddle_puck_collision_count"]:
            # Box2D can report contact on consecutive frames of one bounce.
            # The simulator's restitution listener only logs incoming impacts.
            stats = sim.collision_listener._episode_stats["paddle"]
            new_total = sum(b["count"] for b in stats.values())
            events[k, 0] = new_total - total_hits
            events[k, 1] = 1
            if new_total > total_hits:
                pending = True
            total_hits = new_total
        if pending and poses[k - 1, 3] < 0 <= poses[k, 3]:
            events[k, 2] = 1
            pending = False
        if d or tr:
            reason = "+".join(info["episode_end_reasons"])
            assert reason
            break
    physical = sum(b["count"] for b in sim.get_episode_collision_stats()["paddle"].values())
    assert total_hits == physical and (events[: k + 1, 0] >= 0).all()
    return poses[: k + 1], events[: k + 1], reason, int(rewards)


def replay(spec):
    root, j, start, count = spec
    t, m, sd = j["target"], j["method"], j["seed"]
    key = f"{t}_{m}_{sd}"
    out = root / "traces" / f"{key}_{start:04d}.npz"
    if out.exists():
        return key
    net = load_actor(root / "inputs" / j["file"])
    env = cfg_env(S2["settings"]["s2"]["targets"][t])
    expected = None if m == "initial" else np.load(root / "inputs" / (key + ".npy"))
    poses, events, reasons, lengths, scores = [], [], [], [], []
    for i in range(start, start + count):
        p, e, reason, score = rally(env, net, FIRST + i)
        n = len(p) - 1
        if expected is not None:
            recorded = [n, int(e[:, 1].sum()), score]
            assert recorded == expected[i].tolist(), (key, i, recorded, expected[i])
        poses.append(p)
        events.append(e)
        reasons.append(reason)
        lengths.append(n)
        scores.append(score)
    env.close()
    tmp = out.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(
            f,
            poses=np.concatenate(poses),
            events=np.concatenate(events),
            reason=reasons,
            length=lengths,
            score=scores,
            start=start,
            target=t,
            method=m,
            seed=sd,
        )
    tmp.replace(out)
    return key, start, round(np.mean(lengths), 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--oracle", type=Path)
    p.add_argument("--transfer", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--chunk", type=int, default=100)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.prepare:
        prepare(args.root, args.oracle, args.transfer)
        return
    manifest = json.loads((args.root / "inputs/manifest.json").read_text())
    (args.root / "traces").mkdir(exist_ok=True)
    if args.smoke:
        j = next(
            j for j in manifest if j["target"] == "s2_0" and j["method"] == "direct_2m" and j["seed"] == 0
        )
        net = load_actor(args.root / "inputs" / j["file"])
        env = cfg_env(S2["settings"]["s2"]["targets"]["s2_0"])
        for i in range(12):
            pos, ev, end, r = rally(env, net, FIRST + i)
            assert (np.ptp(pos, axis=0) > 0).all(), pos[:3]
            print(i, len(pos) - 1, ev.sum(axis=0), end, r)
        return
    assert 1000 % args.chunk == 0 and 0 <= args.shard < args.shards
    jobs = [(args.root, j, k, args.chunk) for j in manifest for k in range(0, 1000, args.chunk)]
    np.random.default_rng(28).shuffle(jobs)
    jobs = jobs[args.shard :: args.shards]
    with mp.get_context("fork").Pool(args.workers) as pool:
        for idx, record in enumerate(pool.imap_unordered(replay, jobs), 1):
            print(idx, len(jobs), record, flush=True)


if __name__ == "__main__":
    main()
