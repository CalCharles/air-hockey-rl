"""Frozen CRL S2 juggling diagnostic and independent 35k-step sampling trials."""
import json
import sys
from pathlib import Path

import jax
import numpy as np

from .crl_env import load_sim_config, make_env, policy_state
from .jg0_ctx import CtxLearner
from .train_jg0 import lattice_goals


def choose(method, rng, counts, sums):
    if method == "center":
        return 17
    if method == "uniform":
        return rng.integers(35)
    unseen = np.flatnonzero(counts == 0)
    if len(unseen):
        return rng.choice(unseen)
    means = sums / counts
    if method == "ucb":
        return np.argmax(means + 250 * np.sqrt(2 * np.log(counts.sum()) / counts))
    assert method == "weighted"
    weights = np.exp((means - means.max()) / max(means.std(), 1))
    return rng.choice(35, p=.9 * weights / weights.sum() + .1 / 35)


def run(root, target, method, start, size):
    print(jax.devices(), target, method, start, size, flush=True)
    assert jax.default_backend() == "gpu"
    policy = CtxLearner.load(root / "final_policy.msgpack")
    data = json.loads(Path("configs/crl/sim2sim/targets.json").read_text())
    setting = data["settings"]["s2"]
    sim = data["sims"][setting["sim"]]
    cfg = load_sim_config(max_timesteps=250)
    cfg["simulator_params"].update(sim["sim_overrides"])
    cfg["simulator_params"].update(setting["targets"][target])
    goals = lattice_goals()
    diagnostic = method == "grid"
    n = 35 if diagnostic else size
    envs = [make_env(cfg, 42, sim["action_latency"]) for _ in range(n)]
    output = root / f"{target}_{method}_{start}.csv"
    with output.open("w", buffering=1) as f:
        print("trial,seed,goal,steps,return,hits,total,censored", file=f)
        def episodes(i):
            rng = np.random.default_rng(5000 + start + i)
            counts, sums = np.zeros(35), np.zeros(35)
            total = 0
            for k in range(size if diagnostic else 35000):
                g = i if diagnostic else choose(method, rng, counts, sums)
                seed = 900000 + start + k if diagnostic else 2000000 + (start+i)*40000 + k
                obs, _ = envs[i].reset(seed=seed)
                last = np.zeros(2, np.float32)
                score = hits = steps = 0
                while True:
                    last = yield policy_state(obs, last), goals[g]
                    obs, reward, term, trunc, info = envs[i].step(last)
                    hits += info["paddle_puck_collision_count"]
                    score += reward
                    steps += 1
                    trunc = trunc or steps >= 250
                    total += 1
                    if term or trunc or (not diagnostic and total == 35000):
                        break
                assert np.isfinite(score)
                print(start+i if not diagnostic else start+k, seed, g, steps, score, hits,
                      total, int(not (term or trunc)), sep=",", file=f)
                counts[g] += 1
                sums[g] += score
                if not diagnostic and total == 35000:
                    break
        lanes = [episodes(i) for i in range(n)]
        states = np.zeros((n,32), np.float32)
        commands = np.zeros((n,4), np.float32)
        actions = [None]*n
        while any(lanes):
            for i, lane in enumerate(lanes):
                if lane:
                    try:
                        states[i], commands[i] = lane.send(actions[i])
                    except StopIteration:
                        lanes[i] = None
            if any(lanes):
                actions = np.asarray(policy.sample_actions(jax.numpy.asarray(states),
                                                          jax.numpy.asarray(commands))).copy()
                assert np.isfinite(actions).all()
    print("complete", output, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], *map(int, sys.argv[4:]))
