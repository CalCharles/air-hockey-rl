"""Select a CRL goal whose action best matches a task-specific feedback proposal.

No training-time access to simulator state. Use 40k target steps to select
timing and gain. With --calibrate, search the same 12 configurations across
all three routes and the direct, no-CRL control.
"""

import argparse
import json
import socket
import time
from pathlib import Path

import torch
from torch import nn

from .s2_online import GOALS, DirectCRL, load_actor, save
from .s2_routes import TARGETS, digest, write_json
from .s2_routes_eval import eval_config, play
from .s2_strike import Strike, candidates, search


def calibration():
    """Spend the same 12 choices on steering gain and damping as well as strike timing."""
    return [
        {
            "lateral": "track",
            "threshold": b,
            "lookahead": tau,
            "blend": power,
            "width": 0.07,
            "side_gain": gain,
            "damping": damping,
        }
        for b, tau, power in [(0.46, 0.20, 0.65), (0.38, 0.37, 1.0)]
        for gain in (0.35, 0.65, 1.0)
        for damping in (0.06, 0.12)
    ]


class Projected(nn.Module):
    """Frozen CRL action set with an optional componentwise bounded correction."""

    def __init__(self, base, method, radius, guide):
        super().__init__()
        self.base = base.eval().requires_grad_(False) if method != "tracker" else None
        self.guide = Strike(None, **guide)
        self.method = method
        self.radius = radius
        self.register_buffer("goals", torch.tensor(GOALS))

    def components(self, x):
        aim = self.guide.get_action(x)
        if self.method == "tracker":
            return aim, None, None, aim
        if self.method == "residual":
            i = torch.full((x.shape[0],), 17, dtype=torch.long, device=x.device)
            a = self.base.get_action(x[:, :32])
        else:
            n = self.goals.shape[0]
            inputs = x[:, None, :32].expand(-1, n, -1).reshape(-1, 32)
            goals = self.goals.expand(x.shape[0], -1, -1).reshape(-1, 4)
            proposals = self.base.get_action(inputs, goals).reshape(x.shape[0], n, 2)
            i = (proposals - aim[:, None]).square().sum(-1).argmin(1)
            a = proposals[torch.arange(x.shape[0], device=x.device), i]
        delta = torch.zeros_like(a) if self.method == "goal" else (aim - a).clamp(-self.radius, self.radius)
        return (a + delta).clamp(-1, 1), i, a, aim

    def get_action(self, x):
        return self.components(x)[0]


def load_projected(ckpt):
    base = None if ckpt["project"]["method"] == "tracker" else DirectCRL()
    actor = Projected(base, **ckpt["project"])
    actor.load_state_dict(ckpt["actor"], strict=True)
    return actor.eval()


def run(args):
    torch.set_num_threads(1)
    start = time.monotonic()
    out = args.root / "runs" / args.group / f"{args.target}_{args.method}_{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    base_file = args.root / "base.pt"
    cfg = {k: v for k, v in vars(args).items() if k != "root"}
    choices = calibration() if args.calibrate else candidates("track")
    cfg.update(base_sha256=digest(base_file) if args.method != "tracker" else None, candidates=choices)
    if (out / "config.json").exists():
        saved = json.loads((out / "config.json").read_text())
        saved.setdefault("calibrate", False)
        if saved != cfg:
            raise ValueError("Changed parameters require a separate group")
    if (out / "result.json").exists():
        assert digest(out / "final.pt") == json.loads((out / "result.json").read_text())["final_sha256"]
        return
    write_json(out / "config.json", cfg)
    base = load_actor(base_file) if args.method != "tracker" else None
    models = [{"method": args.method, "radius": args.radius, "guide": g} for g in cfg["candidates"]]
    actors = [Projected(base, **m).eval() for m in models]
    simulation = eval_config(args.target, 250)

    def trial(idx, launch, cap):
        (outcome,) = play(actors[idx], simulation, [launch], cap, 1)
        return outcome

    i, history, records = search(args.seed, args.steps, trial, len(models))
    save({"project": models[i], "actor": actors[i].state_dict(), "config": cfg}, out / "final.pt")
    result = {
        "config": cfg,
        "host": socket.gethostname(),
        "seconds": time.monotonic() - start,
        "winner": i,
        "checkpoints": history,
        "episodes": records,
        "final_sha256": digest(out / "final.pt"),
    }
    write_json(out / "result.json", result)
    print("done", out, i, result["seconds"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--method", choices=("goal", "residual", "hybrid", "tracker"), required=True)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--group", default="project")
    parser.add_argument("--radius", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=40_000)
    run(parser.parse_args())
