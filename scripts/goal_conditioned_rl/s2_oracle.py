"""Train independent task-reward TD3 specialists directly in the five noisy S2 simulators.

Run from the repository root on a GPU host, e.g.
python -m scripts.goal_conditioned_rl.s2_oracle --root OUTPUT --target s2_0 --seed 0

The optimizer and rollout schedule match s2_online.source's task TD3 job.
Only the target physics and noisy observations are used, with no transferred weights.
"""

import argparse
import itertools
import json
import multiprocessing as mp
import os
import socket
from pathlib import Path

import numpy as np
import torch

from .crl_env import policy_state
from .s2_online import CENTER, S2, Learner, action, cfg_env, episode, load_actor, log, reset, save, task_actor

TARGETS = S2["settings"]["s2"]["targets"]
WORKERS, LANES = 8, 5
N = WORKERS * LANES
TEST = list(range(8_000_000, 8_000_100))
VALIDATION = list(range(8_100_000, 8_100_024))
BUDGET = 34_000
INTERVAL = 100_000
BLOCK = 40_000


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def worker(conn, params):
    """Use separate evaluation envs to keep training states and RNG streams intact."""
    while True:
        cmd = conn.recv()
        if cmd is None:
            return
        if isinstance(cmd, tuple):
            path, launches = cmd
            actor = load_actor(path)
            env = cfg_env(params)
            results = []
            for sd in launches:
                rows, hits = episode(env, actor, sd, 250, CENTER)
                results.append(
                    dict(seed=sd, steps=len(rows), score=float(rows[:, 34].sum()), contact_steps=hits)
                )
            conn.send(results)
        elif isinstance(cmd, int):
            # Each worker handles at most 5,000 training transitions in a block.
            seeds = itertools.count(cmd)
            envs = [cfg_env(params) for _ in range(LANES)]
            x = np.stack([reset(e, next(seeds)) for e in envs])
            lengths = np.zeros(LANES, int)
            conn.send(x)
        else:
            rows = np.empty((LANES, 70), np.float32)
            for i, (env, a) in enumerate(zip(envs, cmd, strict=True)):
                o, r, term, trunc, _ = env.step(a.copy())
                y = policy_state(o, a)
                lengths[i] += 1
                end = term or trunc or lengths[i] >= 250
                rows[i, :32] = x[i]
                rows[i, 32:34] = a
                rows[i, 34:36] = r, term
                rows[i, 36:68] = y
                rows[i, 68:] = CENTER, end
                if end:
                    lengths[i] = 0
                    y = reset(env, next(seeds))
                x[i] = y
            conn.send((x, rows))


def score(pipes, path, launches):
    for i, conn in enumerate(pipes):
        conn.send((path, launches[i::WORKERS]))
    scores = sorted((r for conn in pipes for r in conn.recv()), key=lambda r: r["seed"])
    assert [r["seed"] for r in scores] == launches
    assert all(0 <= r["score"] <= r["steps"] <= 250 for r in scores)
    return scores


def mean(rows):
    return float(np.mean([r["score"] for r in rows]))


def train(out, meta, pipes):
    sd, limit = meta["seed"], meta["limit"]
    torch.manual_seed(sd)
    rng = np.random.default_rng(1234 + sd)
    learner = Learner(task_actor(), source=True)
    hist, start = [], 0
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["target"] == meta["target"] and state["seed"] == sd and state["params"] == meta["params"]
        start = state["env_steps"]
        assert start % BLOCK == 0 and start <= limit
        learner.restore(state)
        learner.uq, learner.ua = state["uq"], state["ua"]
        learner.sync()
        learner.replay.add(state["replay"])
        learner.replay.count = start
        rng.bit_generator.state = state["rng"]
        torch.cuda.set_rng_state(state["cuda_rng"])
        hist = state["history"]
        del state
        log("resumed", start)

    for t in range(start, limit, N):
        if t % BLOCK == 0:
            for i, c in enumerate(pipes):
                c.send(20_000_000 + sd * 10_000_000 + (t // BLOCK) * 100_000 + i * 10_000)
            x = np.concatenate([c.recv() for c in pipes])
        if t < 20_000:
            actions = rng.uniform(-1, 1, (N, 2)).astype(np.float32)
        else:
            actions = np.clip(action(learner.cpu, x) + rng.normal(0, 0.1, (N, 2)), -1, 1).astype(np.float32)
        for i, c in enumerate(pipes):
            c.send(actions[i * LANES : (i + 1) * LANES])
        batches = [c.recv() for c in pipes]
        x = np.concatenate([b[0] for b in batches])
        rows = np.concatenate([b[1] for b in batches])
        assert np.isfinite(rows).all()
        learner.replay.add(rows)
        if t >= 20_000:
            learner.train(12, 4)
        step = t + N
        if step % 1_000 == 0:
            learner.sync()
        if step % 20_000 == 0:
            log("progress", step, learner.uq, learner.ua, learner.losses() if learner.uq else [])
        if step in (BUDGET, limit) or step % INTERVAL == 0:
            assert learner.uq == (step - 20_000) // N * 12 and learner.ua == learner.uq // 4
            assert all(torch.isfinite(p).all() for m in learner.models.values() for p in m.parameters())
            assert all(int(v["step"]) == learner.ua for v in learner.ao.state.values())
            assert all(int(v["step"]) == learner.uq for v in learner.qo.state.values())
            path = out / f"step_{step}.pt"
            bundle = dict(learner.weights(), env_steps=step, **meta)
            save(bundle, path)
            if step == BUDGET:
                # A separate short-budget comparison, excluded from checkpoint selection.
                matched = score(pipes, path, TEST[sd * 10 : sd * 10 + 10])
                write_json(out / "budget.json", matched)
                log("matched", step, mean(matched))
            else:
                val = score(pipes, path, VALIDATION)
                hist.append(dict(t=step, val=val, mean=mean(val), losses=learner.losses()))
                write_json(out / "validation.json", hist)
                log("validation", step, mean(val))
            if step % 200_000 == 0:
                # Training restarts all lanes on the next 40k boundary. No episode state is needed here.
                save(
                    dict(
                        bundle,
                        replay=learner.replay.data,
                        rng=rng.bit_generator.state,
                        cuda_rng=torch.cuda.get_rng_state(),
                        history=hist,
                    ),
                    resume,
                )

    best = max(hist, key=lambda r: r["mean"])["t"]
    tests = {}
    for step in sorted({min(1_000_000, limit), limit, best}):
        result = score(pipes, out / f"step_{step}.pt", TEST)
        log("test", step, mean(result))
        tests[str(step)] = result
    budget = json.loads((out / "budget.json").read_text())
    write_json(
        out / "result.json",
        dict(**meta, selected=best, tests=tests, history=hist, budget=budget, ua=learner.ua, uq=learner.uq),
    )
    log("finished", meta["target"], sd, mean(tests[str(limit)]), best, mean(tests[str(best)]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--target", choices=TARGETS, required=True)
    p.add_argument("--seed", type=int, choices=range(3), required=True)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    out = args.root / ("smoke" if args.smoke else "targets") / f"{args.target}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        log("already complete", out)
        return
    meta = dict(
        target=args.target,
        params=TARGETS[args.target],
        seed=args.seed,
        limit=40_000 if args.smoke else 2_000_000,
        host=socket.gethostname(),
        gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
    )
    assert S2["settings"]["s2"]["sim"] == "noisy"
    log("launch", meta)
    ctx = mp.get_context("fork")
    workers, pipes = [], []
    for i in range(WORKERS):
        c, w = ctx.Pipe()
        proc = ctx.Process(target=worker, args=(w, meta["params"]), daemon=True)
        proc.start()
        w.close()
        pipes.append(c)
        workers.append(proc)
    try:
        train(out, meta, pipes)
    finally:
        for c in pipes:
            try:
                c.send(None)
            except (BrokenPipeError, ConnectionResetError):
                pass
        for proc in workers:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join()


if __name__ == "__main__":
    main()
