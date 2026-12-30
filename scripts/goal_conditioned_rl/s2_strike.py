"""Search a structured longitudinal residual on one noisy target, with frozen CRL.

Train using fresh launches, no simulator state, and only the target episode return.
All candidate comparisons count against --steps. Independent scoring uses s2_routes_eval.

    python -m scripts.goal_conditioned_rl.s2_strike --root ROOT --target s2_0 --seed 0

The timing rule is a juggling-specific hypothesis motivated by earlier S2 replays.
No reward was used to train the CRL member. With --lateral track or zero the
controller does not query CRL at all. Use a distinct --group for each ablation.
"""

import argparse
import json
import socket
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .s2_online import DirectCRL, load_actor, save
from .s2_routes import TARGETS, digest, write_json
from .s2_routes_eval import eval_config, play
from .train_jg0 import PUCK_R, TABLE_Y

CAP = 250
# Fraction of the interaction budget used before pruning, number of survivors.
PRUNE = ((0.32, 6), (0.60, 3), (0.80, 2))


def candidates(lateral):
    """Same fixed search space in each simulator, including the proxy."""
    return [
        {"lateral": lateral, "threshold": b, "lookahead": tau, "blend": weight, "width": 0.07}
        for b in (0.38, 0.46, 0.54)
        for tau in (0.20, 0.37)
        for weight in (0.65, 1.0)
    ]


class Strike(nn.Module):
    """Blend the base's x command toward a predicted strike, retain lateral steering."""

    def __init__(self, base, *, lateral, threshold, lookahead, blend, width, side_gain=1.0, damping=0.12):
        super().__init__()
        if lateral not in ("crl", "track", "zero") or not 0 <= blend <= 1 or width <= 0:
            raise ValueError("Invalid strike configuration")
        self.base = base.requires_grad_(False).eval() if lateral == "crl" else None
        self.lateral = lateral
        self.threshold = threshold
        self.lookahead = lookahead
        self.blend = blend
        self.width = width
        self.side_gain = side_gain
        self.damping = damping

    def crl_command(self, x):
        return self.base.get_action(x[:, :32])

    def get_action(self, x):
        # x = 30 real observations, 2 previous command values, optional history.
        # The five puck observations span four intervals of 50 ms.
        pad = x[:, 12:14]
        puck = x[:, 27:29]
        velocity = (5.0 * (puck - x[:, 15:17])).clamp(-2.0, 2.0)
        projected = puck[:, 0] + self.lookahead * velocity[:, 0]
        # +x points toward the robot. Taper retraction near the back of the table.
        strike = torch.tanh((self.threshold - projected) / self.width)
        strike = torch.minimum(strike, ((0.80 - pad[:, 0]) * 8.0).clamp(0.0, 1.0))
        if self.lateral == "crl":
            command = self.crl_command(x)
            forward = (1.0 - self.blend) * command[:, 0] + self.blend * strike
            side = command[:, 1]
        else:
            # Control for the role of the pretrained policy. The missing
            # longitudinal base action is zero, so blend acts as a gain.
            forward = self.blend * strike
            side = torch.zeros_like(forward)
            if self.lateral == "track":
                # Extrapolate lateral position with reflection at the side rails.
                wall = TABLE_Y - PUCK_R
                predicted = puck[:, 1] + 0.25 * velocity[:, 1]
                aim = wall - ((predicted + wall).remainder(4.0 * wall) - 2.0 * wall).abs()
                pad_speed = (pad[:, 1] - x[:, 7]) / 0.1
                side = self.side_gain * torch.tanh((aim - pad[:, 1] - self.damping * pad_speed) / 0.09)
        return torch.stack((forward, side), dim=-1).clamp(-1.0, 1.0)


def load_strike(ckpt_dict):
    """Load an actor-only checkpoint. Ablations contain no CRL weights."""
    cfg = ckpt_dict["strike"]
    base = DirectCRL() if cfg["lateral"] == "crl" else None
    policy = Strike(base, **cfg)
    policy.load_state_dict(ckpt_dict["actor"], strict=True)
    return policy.eval()


def search(seed, steps, trial, count=12):
    """Successive halving by raw mean score, eliminating only after balanced rounds.

    trial(index, launch, cap) must return a dict with steps, score and timeout.
    A final censored episode consumes its full cost but is excluded from ranking.
    """
    if not (0 <= seed < 10000 and CAP * count <= steps <= 40000):
        raise ValueError("Invalid seed or step budget")
    rng = np.random.default_rng(100_000 + seed)
    launches = iter(rng.permutation(40000) + 40_000_000 + 40_000 * seed)
    active = list(range(count))
    logs, snapshots = [], []
    scores = [[] for _ in active]
    used = 0
    while used < steps:
        for idx in rng.permutation(active).tolist():
            cap = min(CAP, steps - used)
            launch = int(next(launches))
            row = trial(idx, launch, cap)
            if not (0 < row["steps"] <= cap and 0 <= row["score"] <= row["steps"]):
                raise ValueError(f"Invalid episode: {row}")
            used += row["steps"]
            cut = cap < CAP and row["timeout"]
            if not cut:
                scores[idx].append(row["score"])
            logs.append(dict(row, seed=launch, candidate=idx, t=used, cut=bool(cut)))
            if used == steps:
                break
        final = used == steps
        stage = len(snapshots)
        if final or (stage < len(PRUNE) and used >= steps * PRUNE[stage][0]):
            means = {i: float(np.mean(scores[i])) for i in active}
            ranking = sorted(active, key=lambda i: (-means[i], i))
            active = ranking[: 1 if final else PRUNE[stage][1]]
            snapshots.append(
                {
                    "step": used,
                    "mean": means,
                    "counts": {i: len(scores[i]) for i in means},
                    "survivors": active,
                    "winner": ranking[0],
                }
            )
    assert used == steps and len({r["seed"] for r in logs}) == len(logs)
    return active[0], snapshots, logs


def train(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    root = args.root
    job = f"{args.target}_strike_{args.seed}"
    out = root / "runs" / args.group / job
    out.mkdir(parents=True, exist_ok=True)
    choices = candidates(args.lateral)
    base_file = root / "base.pt"
    config = {
        "target": args.target,
        "method": "strike",
        "group": args.group,
        "seed": args.seed,
        "steps": args.steps,
        "cap": CAP,
        "candidates": choices,
        "prune": [list(p) for p in PRUNE],
        "lateral": args.lateral,
        "base_sha256": digest(base_file) if args.lateral == "crl" else None,
    }
    meta_path = out / "config.json"
    if meta_path.exists() and json.loads(meta_path.read_text()) != config:
        raise ValueError("Choose another group for a changed configuration")
    if (out / "result.json").exists():
        if digest(out / "final.pt") != json.loads((out / "result.json").read_text())["final_sha256"]:
            raise ValueError("Completed run has inconsistent checkpoint")
        print("Already complete", job)
        return
    write_json(meta_path, config)
    base = load_actor(base_file) if args.lateral == "crl" else None
    if base is not None and not isinstance(base, DirectCRL):
        raise ValueError("Expected a frozen DirectCRL checkpoint")
    actors = [Strike(base, **choice).eval() for choice in choices]
    cfg = eval_config(args.target, CAP)

    def trial(idx, launch, cap):
        (row,) = play(actors[idx], cfg, [launch], cap, batch_size=1)
        assert row["launch"] == launch
        return row

    winner, checkpoints, episodes = search(args.seed, args.steps, trial, len(choices))
    actor = actors[winner]
    save(
        {"strike": choices[winner], "actor": actor.state_dict(), "step": args.steps, "config": config},
        out / "final.pt",
    )
    loaded = load_strike(torch.load(out / "final.pt", map_location="cpu", weights_only=True))
    with torch.inference_mode():
        probe = torch.randn(32, 432, generator=torch.Generator().manual_seed(0))
        actions = loaded.get_action(probe)
        assert torch.equal(actions, actor.get_action(probe)) and (actions.abs() <= 1).all()
        if base is not None:
            orig = load_actor(base_file)
            assert all(torch.equal(v, orig.state_dict()[k]) for k, v in loaded.base.state_dict().items())
    result = {
        "config": config,
        "host": socket.gethostname(),
        "seconds": time.monotonic() - start,
        "steps": sum(row["steps"] for row in episodes),
        "winner": winner,
        "strike": choices[winner],
        "checkpoints": checkpoints,
        "episodes": episodes,
        "final_sha256": digest(out / "final.pt"),
    }
    write_json(out / "result.json", result)
    print("done", job, args.steps, len(episodes), choices[winner], result["seconds"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--target", required=True, choices=TARGETS)
    parser.add_argument("--group", default="strike")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--lateral", choices=("crl", "track", "zero"), default="crl")
    train(parser.parse_args())


if __name__ == "__main__":
    main()
