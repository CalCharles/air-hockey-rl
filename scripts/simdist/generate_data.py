"""SimDist pretraining data from the clean source sim (reference: scripts/generate_data.py + config).

Per episode the behaviour policy is the expert with probability `--expert-prob` (0.5), else a
sub-optimal policy drawn uniformly from the expert run's intermediate checkpoints, the warm-start
actor and a random policy. Actions are corrupted with Gaussian noise in alternating windows
(noise on for U[1, 5] steps, off for U[5, 20]; per-episode std log-uniform in
[--min-noise, --max-noise]; no noise at all with probability 0.025). A step is flagged `expert`
only when the expert acted and no noise was added (BC targets). Value labels are the expert's
critic V_e(o) = min_i Q_i(o, pi_e(o)), inverse-h-transformed to reward units, for every
observation regardless of the behaviour policy; terminal observations get 0.

    .venv/bin/python -m scripts.simdist.generate_data \
        --expert runs/td3/clean_juggle_g0995/seed4 --steps 4000000 --workers 48 \
        --out runs/simdist/data/clean_seed4.npz
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import torch

from scripts.simdist.common import (SOURCE_CONFIG, WARM_START_ACTOR, Expert, episode_config,
                                    juggle_stats, load_air_hockey_config, make_env, mean_se)
from scripts.simdist.data import EpisodeStore


def behaviour_pool(expert_dir: Path, extra: list[str]) -> list[str]:
    ckpts = sorted((p for p in expert_dir.glob("checkpoint_*") if (p / "model.pth").exists()),
                   key=lambda p: int(p.name.split("_")[1]))
    final = max((int(p.name.split("_")[1]) for p in ckpts), default=None)
    pool = [str(p) for p in ckpts if int(p.name.split("_")[1]) != final]  # final == expert
    return pool + list(extra) + ["random"]


class NoiseSchedule:
    def __init__(self, rng: np.random.Generator, min_noise: float, max_noise: float):
        self.rng = rng
        self.never = rng.random() < 0.025
        self.std = float(np.exp(rng.uniform(np.log(min_noise), np.log(max_noise))))
        self.on, self.left = False, int(rng.integers(5, 21))

    def __call__(self) -> float:
        if self.never:
            return 0.0
        if self.left == 0:
            self.on = not self.on
            self.left = int(self.rng.integers(1, 6) if self.on else self.rng.integers(5, 21))
        self.left -= 1
        return self.std if self.on else 0.0


def worker(job: dict) -> tuple[EpisodeStore, list]:
    torch.set_num_threads(1)
    rng = np.random.default_rng(job["seed"])
    base = load_air_hockey_config(job["config"])
    expert = Expert(job["expert"])
    policies = {"random": None}
    store, rows = EpisodeStore(), []
    while store.num_steps < job["steps"]:
        ep_seed = int(rng.integers(0, 2**31 - 1))
        use_expert = rng.random() < job["expert_prob"]
        name = "expert" if use_expert else str(rng.choice(job["pool"]))
        if name not in policies and name != "expert":
            policies[name] = Expert(name, with_critic=False)
        policy = expert if use_expert else policies[name]
        dr = rng.random() < job["dr_prob"]
        env, obs = make_env(episode_config(base, seed=ep_seed, max_timesteps=job["max_steps"] + 1,
                                           domain_random=dr), ep_seed)
        noise = NoiseSchedule(rng, job["min_noise"], job["max_noise"])
        last = np.zeros(2, np.float32)
        rand_a = rng.uniform(-1, 1, 2).astype(np.float32)
        O, A, R, X = [obs], [], [], []
        terminated = False
        try:
            for _ in range(job["max_steps"]):
                if policy is None:  # random: slowly varying uniform targets
                    if rng.random() < 0.2:
                        rand_a = rng.uniform(-1, 1, 2).astype(np.float32)
                    a = rand_a.copy()
                else:
                    a = policy.act(obs, last)
                std = noise()
                if std > 0:
                    a = np.clip(a + rng.normal(0, std, 2), -1, 1).astype(np.float32)
                obs, r, term, trunc, info = env.step(a)
                obs = np.asarray(obs, np.float32)
                O.append(obs); A.append(a); R.append(float(np.asarray(r).reshape(-1)[0]))
                X.append(use_expert and std == 0)
                last = a
                if term or trunc:
                    terminated = bool(term)
                    break
        finally:
            env.close()
        O = np.asarray(O, np.float32)
        prev = np.concatenate([np.zeros((1, 2), np.float32), np.asarray(A, np.float32)])
        values = expert.value(O, prev)
        if terminated:
            values[-1] = 0.0
        store.add(O, A, R, terminated, values, X)
        rows.append({"policy": name, "dr": dr, "len": len(A), "terminated": terminated,
                     "juggles": juggle_stats(O[1:])[1], "return": float(np.sum(R))})
    return store, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--expert", required=True, help="TD3 run dir of the expert (model.pth, qf1/2.pth, checkpoint_*)")
    ap.add_argument("--extra-policies", nargs="*", default=[WARM_START_ACTOR],
                    help="more sub-optimal actor dirs (default: the warm-start source actor)")
    ap.add_argument("--config", default=SOURCE_CONFIG)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=4_000_000)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=1000, help="episode cap during data generation")
    ap.add_argument("--expert-prob", type=float, default=0.5)
    ap.add_argument("--dr-prob", type=float, default=0.5,
                    help="fraction of episodes with the config's +-25%% physics randomization")
    ap.add_argument("--min-noise", type=float, default=0.05)
    ap.add_argument("--max-noise", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    cli = ap.parse_args()

    pool = behaviour_pool(Path(cli.expert), cli.extra_policies)
    print(f"sub-optimal pool ({len(pool)}): {pool}", flush=True)
    per = -(-cli.steps // cli.workers)
    jobs = [dict(seed=cli.seed * 100003 + i, config=cli.config, expert=cli.expert, pool=pool,
                 steps=per, max_steps=cli.max_steps, expert_prob=cli.expert_prob, dr_prob=cli.dr_prob,
                 min_noise=cli.min_noise, max_noise=cli.max_noise) for i in range(cli.workers)]
    t0 = time.time()
    store, rows = EpisodeStore(), []
    with mp.get_context("spawn").Pool(cli.workers) as p:
        for s, r in p.imap_unordered(worker, jobs):
            store.extend(s)
            rows.extend(r)
    exp_rows = [r for r in rows if r["policy"] == "expert"]
    sub_rows = [r for r in rows if r["policy"] != "expert"]
    arr_expert = np.concatenate(store.expert)
    meta = {
        "expert": cli.expert, "config": cli.config, "gamma": Expert(cli.expert, with_critic=False).gamma,
        "pool": pool, "args": vars(cli), "episodes": len(store), "steps": store.num_steps,
        "expert_action_fraction": float(arr_expert.mean()),
        "expert_episode_len_mean_se": mean_se([r["len"] for r in exp_rows]),
        "suboptimal_episode_len_mean_se": mean_se([r["len"] for r in sub_rows]),
        "terminated_fraction": float(np.mean([r["terminated"] for r in rows])),
    }
    store.save(cli.out, meta)
    Path(cli.out).with_suffix(".episodes.json").write_text(__import__("json").dumps(rows))
    print(f"{store.num_steps} steps / {len(store)} episodes in {time.time() - t0:.0f}s -> {cli.out}")
    for k in ("expert_action_fraction", "expert_episode_len_mean_se", "suboptimal_episode_len_mean_se",
              "terminated_fraction"):
        print(f"  {k}: {meta[k]}")


if __name__ == "__main__":
    main()
