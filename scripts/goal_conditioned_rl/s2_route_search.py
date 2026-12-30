"""Episodic policy search for a small, state-dependent CRL adapter.

Each trial uses one fresh target and independent launch seeds. Rank candidates
on downstream returns only. Both exploration and final selection count against
--steps. No common-launch resets, simulator state, or pre-fitted task critics.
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

from .s2_lead import collect, features, fit
from .s2_online import DirectCRL, cfg_env, load_actor, log, save
from .s2_routes import STATE, TARGETS, ShortPolicy, digest, rollout, write_json
from .train_jg0 import PUCK_R, TABLE_X_TOP, TABLE_Y


class AffineAdapter(nn.Module):
    """Position and velocity corrections, with lateral reflection symmetry."""

    def __init__(self, base, method, scale=0.65, forecast=False):
        super().__init__()
        self.base = base.eval().requires_grad_(False) if method != "direct" else None
        if forecast and self.base is None:
            raise ValueError("The direct control searches from scratch without forecasting")
        self.register_buffer("predictor", torch.zeros(43, 30) if forecast else None)
        self.method = method
        self.goal = method in ("goal", "hybrid")
        self.residual = method in ("residual", "hybrid")
        self.register_buffer("reach", torch.tensor([-TABLE_X_TOP / 2 - PUCK_R, TABLE_Y - PUCK_R]))
        self.register_buffer("scale", torch.tensor([scale, min(0.20, scale)]))
        self.register_buffer("theta", torch.zeros(12 if method == "hybrid" else 6))

    def get_action(self, state):
        x = state[:, :32]
        if self.predictor is not None:
            delta = (features(state) @ self.predictor).clamp(-0.5, 0.5)
            x = torch.cat((x[:, :30] + delta, x[:, 30:32]), 1)
        # x and y here are robot-frame longitudinal and lateral axes. Use only
        # the current and four-step-old observations, including sensing noise.
        pos, paddle = x[:, 27:29], x[:, 12:14]
        v = ((pos - x[:, 15:17]) * 5).clamp(-2.0, 2.0)
        params = self.theta.view(-1, 6)
        z = (
            params[:, 0]
            + params[:, 1] * ((pos[:, :1] - 0.3) * 3)
            + params[:, 2] * v[:, :1]
            + params[:, 3] * ((paddle[:, :1] - 0.7) * 5)
        )
        lateral = params[:, 4] * ((pos[:, 1:] - paddle[:, 1:]) * 3) + params[:, 5] * v[:, 1:]
        output = torch.stack((z, lateral), dim=-1).tanh()
        if self.base is None:
            return output[:, 0]
        g = self.base.goal.expand(len(x), -1)
        if self.goal:
            g = torch.cat((g[:, :2] + self.reach * output[:, 0], g[:, 2:]), dim=1)
        action = self.base.get_action(x, g)
        if self.residual:
            action = (action + self.scale * output[:, -1]).clamp(-1, 1)
        return action


def load_affine(ckpt):
    net = AffineAdapter(None if ckpt["affine"]["method"] == "direct" else DirectCRL(), **ckpt["affine"])
    net.load_state_dict(ckpt["actor"], strict=True)
    return net.eval()


def optimize(dimension, steps, rng, play):
    """Four rounds of elite fitting and a fresh, balanced finalist comparison.

    Do complete passes over a pool in shuffled order. If the budget expires part
    way through a pass, that incomplete pass is charged and omitted from ranking.
    """
    center = np.zeros(dimension)
    spread = np.ones(dimension)
    elites = []
    history = []
    used = 0
    for i, pct in enumerate((0.16, 0.32, 0.48, 0.64, 1.0)):
        if i < 4:
            candidates = center + rng.normal(size=(10, dimension)) * spread
            candidates[0] = center
            if elites:
                candidates[1] = elites[-1]
        else:
            candidates = np.stack([np.zeros_like(center), center, *elites[-3:]])
        scores = []
        while used < int(steps * pct) and used < steps:
            batch = np.full(len(candidates), np.nan)
            for j in rng.permutation(len(candidates)):
                if used == steps:
                    break
                count, score, complete = play(candidates[j], min(250, steps - used), i, int(j))
                used += count
                if complete:
                    batch[j] = score
            if np.isfinite(batch).all():
                scores.append(batch.tolist())
        if not scores:
            raise ValueError("Insufficient steps to score every candidate")
        means = np.mean(scores, axis=0)
        order = np.argsort(-means, kind="stable")
        k = int(order[0])
        elites.append(candidates[k].copy())
        top = candidates[order[:3]]
        center = 0.25 * center + 0.75 * top.mean(axis=0)
        spread = np.clip(0.5 * spread + 0.5 * top.std(axis=0), 0.25, 1.25)
        history.append(
            {
                "t": used,
                "candidates": candidates.tolist(),
                "means": means.tolist(),
                "trials": len(scores),
                "winner": k,
            }
        )
        log("round", i, used, k, means.round(2), len(scores))
    assert used == steps
    return elites[-1], history


def run(args):
    out = args.root / "runs" / args.group / f"{args.target}_{args.method}_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k != "root"}
    if not args.forecast:
        del config["forecast"]
    config["base_sha256"] = None if args.method == "direct" else digest(args.root / "base.pt")
    if (out / "config.json").exists() and json.loads((out / "config.json").read_text()) != config:
        raise ValueError("Use a different group for a different configuration")
    if (out / "result.json").exists():
        assert json.loads((out / "result.json").read_text())["config"] == config
        return
    write_json(out / "config.json", config)
    start = time.monotonic()
    torch.set_num_threads(1)
    torch.manual_seed(100 + args.seed)
    np.random.seed(100 + args.seed)
    random.seed(100 + args.seed)
    env = cfg_env(TARGETS[args.target])
    cfg = {"method": args.method, "scale": args.scale}
    base = None if args.method == "direct" else load_actor(args.root / "base.pt")
    if args.forecast:
        cfg["forecast"] = True
    actor = AffineAdapter(base, **cfg)
    episodes = []
    remaining = args.steps
    if args.forecast:
        warm, episodes = collect(env, ShortPolicy(base), args.seed)
        actor.predictor.copy_(fit(warm, 2))
        remaining -= len(warm)
        assert remaining >= 25000
        save(
            {"actor": actor.state_dict(), "affine": cfg, "config": config, "step": len(warm)},
            out / "forecast.pt",
        )

    def play(theta, cap, generation, candidate):
        seed = 22_000_000 + args.seed * 100_000 + len(episodes)
        actor.theta.copy_(torch.as_tensor(theta))
        rows = rollout(env, actor, seed, cap, 0.0)
        score = float(rows[:, STATE + 2].sum())
        complete = len(rows) == 250 or len(rows) < cap or bool(rows[-1, STATE + 3])
        episodes.append(
            {
                "seed": seed,
                "generation": generation,
                "candidate": candidate,
                "steps": len(rows),
                "score": score,
                "complete": complete,
            }
        )
        return len(rows), score, complete

    theta, rounds = optimize(len(actor.theta), remaining, np.random.default_rng(args.seed + 100), play)
    for record in rounds:
        record["t"] += args.steps - remaining
    env.close()
    actor.theta.copy_(torch.as_tensor(theta))
    assert sum(r["steps"] for r in episodes) == args.steps
    save({"actor": actor.state_dict(), "affine": cfg, "config": config}, out / "final.pt")
    result = {
        "config": config,
        "episodes": episodes,
        "rounds": rounds,
        "best": theta.tolist(),
        "host": socket.gethostname(),
        "seconds": time.monotonic() - start,
        "final_sha256": digest(out / "final.pt"),
    }
    write_json(out / "result.json", result)
    log("done", out, result["seconds"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--group", default="affine")
    p.add_argument("--target", choices=TARGETS, required=True)
    p.add_argument("--method", choices=("goal", "residual", "hybrid", "direct"), required=True)
    p.add_argument("--forecast", action="store_true", help="Use 5k target steps to fit a two-step lead")
    p.add_argument("--steps", type=int, default=40_000)
    p.add_argument("--scale", type=float, default=0.65)
    p.add_argument("--seed", type=int, default=0)
    run(p.parse_args())
