"""Export a single-step CPU policy for offline use with the table observation format.

Usage after running s2_project
    python -m scripts.goal_conditioned_rl.s2_routes_export --checkpoint final.pt --out hybrid.ts

Then only PyTorch is needed to load the step function
    f = torch.jit.load("hybrid.ts", map_location="cpu").eval()
    command = f(observation_30, previous_command_2)

Both inputs are flat float32 tensors. Start each episode with a zero command.
The caller is responsible for the five-frame observation and for resets.
"""

import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from .s2_project import Projected
from .s2_routes import digest, load_policy, write_json
from .s2_routes_eval import eval_config, play


class Step(nn.Module):
    def __init__(self, policy):
        super().__init__()
        if not isinstance(policy, Projected):
            raise TypeError("Expected a calibrated or projected CRL policy")
        self.policy = policy

    def forward(self, obs, previous):
        x = torch.cat((obs.reshape(1, 30), previous.reshape(1, 2)), 1)
        return self.policy.get_action(x).reshape(2)


class Check:
    def __init__(self, policy, exported):
        self.original = policy
        self.exported = exported
        self.steps = 0

    def get_action(self, x):
        actual = self.exported(x[0, :30], x[0, 30:32]).reshape(1, 2)
        expected = self.original.get_action(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.steps += 1
        return actual


def export(checkpoint, out, count):
    torch.set_num_threads(1)
    if count < 1 or out.suffix != ".ts" or checkpoint.resolve() == out.resolve():
        raise ValueError("Use a positive launch count and a new .ts file")
    config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
    policy = load_policy(checkpoint)
    target = config["target"]
    first = 14_000_000 if target.startswith("new") else 13_000_000
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    try:
        model = torch.jit.trace(Step(policy).eval(), (torch.zeros(30), torch.zeros(2)))
        torch.jit.save(model, str(tmp))
        probe = Check(policy, torch.jit.load(str(tmp), map_location="cpu").eval())
        observed = play(probe, eval_config(target, 250), range(first, first + count), 250, 1)
        test = checkpoint.parent / "test.csv"
        if test.exists():
            with test.open() as stream:
                reference = list(csv.DictReader(stream))[:count]
            for row, record in zip(observed, reference, strict=True):
                assert all(str(v) == record[k] for k, v in row.items())
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    info = {
        "target": target,
        "method": config["method"],
        "seed": config["seed"],
        "source_sha256": digest(checkpoint),
        "export_sha256": digest(out),
        "inputs": ["observation float32[30]", "previous issued command float32[2]"],
        "output": "command float32[2]",
        "first": first,
        "matched_episodes": count,
        "matched_commands": probe.steps,
        "torch": str(torch.__version__),
    }
    print(info)
    write_json(out.with_suffix(".json"), info)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=16)
    export(**vars(parser.parse_args()))
