"""Evaluate the fixed menu before adaptation. No training or selection.

Run once for each target, method and candidate. Compare the uniform mixture
with the selected model using exactly the same 128 launches in s2_routes_report.
"""

import argparse
import csv
from pathlib import Path

import torch

from .s2_online import load_actor
from .s2_project import Projected, calibration
from .s2_routes import TARGETS
from .s2_routes_eval import eval_config, play


class Probe:
    """Count goal choices and command differences on the actual visited states."""

    def __init__(self, policy):
        self.policy = policy
        self.actions = []

    def get_action(self, x):
        command, goal, base, proposal = self.policy.components(x)
        if goal is not None:
            self.actions.append(torch.cat([goal[:, None], command, base, proposal], dim=1))
        return command

    def stats(self):
        if not self.actions:
            return {}
        x = torch.cat(self.actions)
        self.actions.clear()
        goal, action, base, guide = x[:, 0], x[:, 1:3], x[:, 3:5], x[:, 5:7]
        return {
            "off_center": int((goal != 17).sum()),
            "switches": int((goal[1:] != goal[:-1]).sum()),
            "correction_abs": float((action - base).abs().sum()),
            "discrepancy_abs": float((action - guide).abs().sum()),
            "beyond_radius": int(((base - guide).abs() > self.policy.radius).any(1).sum()),
        }


def evaluate(root, target, method, candidate, first=13_000_000, count=128):
    torch.set_num_threads(1)
    out = root / "runs" / "ablation" / f"{target}_{method}_{candidate}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = eval_config(target, 250)
    actor = load_actor(root / "base.pt") if method != "tracker" else None
    policy = Probe(Projected(actor, method, 0.15, calibration()[candidate]).eval())
    rows = []
    for launch in range(first, first + count):
        (row,) = play(policy, cfg, [launch], 250, 1)
        row.update(target=target, method=method, candidate=candidate, **policy.stats())
        rows.append(row)
    temp = out / "population.tmp"
    with temp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(out / "population.csv")
    print(out, len(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--target", choices=TARGETS, required=True)
    parser.add_argument("--method", choices=("goal", "residual", "hybrid", "tracker"), required=True)
    parser.add_argument("--candidate", type=int, choices=range(12), required=True)
    parser.add_argument("--first", type=int, default=13_000_000)
    parser.add_argument("--count", type=int, default=128)
    evaluate(**vars(parser.parse_args()))
