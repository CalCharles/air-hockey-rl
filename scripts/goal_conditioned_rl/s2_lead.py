"""Predict a short observation lead from the first 5k target transitions.

Ridge fits forecast the paddle and puck trajectories without using reward.
The remaining target budget chooses a forecast horizon and command gain by
successive halving. No model fitting uses further rollouts or simulator state.
"""

import argparse
import json
import random
import socket
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .s2_online import DirectCRL, cfg_env, load_actor, save
from .s2_routes import STATE, TARGETS, ShortPolicy, digest, rollout, write_json
from .s2_routes_eval import eval_config, play
from .s2_strike import Strike, candidates, search


def features(x):
    # 5 frames of noisy positions and validity flags, last 6 commands, intercept.
    return torch.cat(
        (x[:, :30], x[:, -48:].reshape(-1, 6, 8)[:, :, -2:].reshape(-1, 12), torch.ones_like(x[:, :1])), 1
    )


def fit(rows, horizon):
    """Never cross a reset or use the current command in a predictor input."""
    ids = np.flatnonzero(rows[:, -2])
    start = np.r_[0, ids[:-1] + 1]
    ix = np.concatenate([np.arange(a, b + 1 - horizon) for a, b in zip(start, ids) if b + 1 - a > horizon])
    assert len(ix)
    x = torch.from_numpy(rows[ix, :STATE]).double()
    future = torch.from_numpy(rows[ix + horizon, :30]).double()
    delta = future - x[:, :30]
    delta[:, 2::3] = 0
    p = features(x)
    gram = p.T @ p
    beta = torch.linalg.solve(gram + torch.eye(len(gram)) * 0.1, p.T @ delta)
    return beta.float()


class Lead(nn.Module):
    def __init__(self, base, predictor, gain):
        super().__init__()
        self.base = base.eval().requires_grad_(False)
        self.gain = gain
        self.register_buffer("predictor", predictor)

    def get_action(self, x):
        lead = features(x) @ self.predictor
        corrected = x[:, :30] + lead.clamp(-0.5, 0.5)
        a = self.base.get_action(torch.cat((corrected, x[:, 30:32]), 1))
        return (self.gain * a).clamp(-1, 1)


def load_lead(ckpt):
    actor = make_policy(DirectCRL(), torch.zeros(43, 30), ckpt["lead"])
    actor.load_state_dict(ckpt["actor"], strict=True)
    return actor.eval()


def make_policy(base, predictor, choice):
    actor = Lead(base, predictor, choice["gain"])
    if "strike" in choice:
        # The strike rule uses the current observation. The frozen base sees
        # the estimated observation at application of the issued command.
        return ForecastStrike(actor, **choice["strike"])
    return actor


class ForecastStrike(Strike):
    def crl_command(self, x):
        # The predictor also needs the issued command history.
        return self.base.get_action(x)


def collect(env, frozen, adapt_seed):
    """Collect the first 5k observations and commands of the target trial."""
    warm, notes = [], []
    used = 0
    while used < 5000:
        seed = 10_000_000 + 100_000 * adapt_seed + len(warm)
        rows = rollout(env, frozen, seed, min(250, 5000 - used), 0.1)
        used += len(rows)
        warm.append(rows)
        notes.append(
            {"seed": seed, "steps": len(rows), "score": float(rows[:, STATE + 2].sum()), "warm": True}
        )
    rows = np.concatenate(warm)
    return rows, notes


def run(args):
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(200 + args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    base_file = args.root / "base.pt"
    out = args.root / "runs" / args.group / f"{args.target}_lead_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    choices = [{"lead": i, "gain": g} for i in (0, 2, 4, 6) for g in (1.0, 0.65, 1.45)]
    if args.strike:
        choices = [{"lead": 2, "gain": 1.0, "strike": c} for c in candidates("crl")]
    cfg = {
        "method": "lead",
        "target": args.target,
        "steps": 40000,
        "warm": 5000,
        "group": args.group,
        "base_sha256": digest(base_file),
        "seed": args.seed,
        "candidates": choices,
    }
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != cfg:
        raise ValueError("Use a fresh group")
    if (out / "result.json").exists():
        return
    write_json(out / "config.json", cfg)
    base = load_actor(base_file)
    frozen = ShortPolicy(base)
    env = cfg_env(TARGETS[args.target])
    rows, notes = collect(env, frozen, args.seed)
    env.close()
    predictors = {i: fit(rows, i) for i in (0, 2, 4, 6)}
    # Estimate paddle motion only while its next two commands are already queued.
    for i in (4, 6):
        predictors[i][:, :15] = predictors[2][:, :15]
    nets = [make_policy(base, predictors[choice["lead"]], choice) for choice in choices]
    sim = eval_config(args.target, 250)

    def trial(index, launch, cap):
        (row,) = play(nets[index], sim, [launch], cap, 1)
        return row

    winner, history, episodes = search(args.seed, 35000, trial)
    save({"lead": choices[winner], "actor": nets[winner].state_dict(), "config": cfg}, out / "final.pt")
    write_json(
        out / "result.json",
        {
            "config": cfg,
            "episodes": notes + episodes,
            "winner": winner,
            "checkpoints": history,
            "seconds": time.monotonic() - start,
            "host": socket.gethostname(),
            "final_sha256": digest(out / "final.pt"),
        },
    )
    print("done", out, choices[winner])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--group", default="lead")
    parser.add_argument("--strike", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    run(parser.parse_args())
