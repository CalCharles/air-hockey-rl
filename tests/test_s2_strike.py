"""Offline checks for the target-only structured residual search."""

import json
from argparse import Namespace

import pytest
import torch

from scripts.goal_conditioned_rl import s2_strike as mod


class Fixed(torch.nn.Module):
    def get_action(self, x):
        assert x.shape[1] == 32
        return x[:, 30:32]


def test_longitudinal_timing_keeps_lateral_and_freezes_base():
    base = Fixed()
    base.register_parameter("param", torch.nn.Parameter(torch.tensor(1.0)))
    net = mod.Strike(base, lateral="crl", threshold=0.46, lookahead=0.32, width=0.07, blend=1.0)
    assert not base.param.requires_grad
    x = torch.zeros(3, 432)
    x[:, 12] = 0.65
    x[:, 15] = torch.tensor([0.3, 0.1, 0.3])
    x[:, 27] = 0.3
    x[:, 31] = torch.tensor([-0.8, 0.3, 0.9])
    x[2, 12] = 0.82
    a = net.get_action(x)
    assert a[0, 0] > 0.9 and a[1, 0] < -0.9 and a[2, 0] == 0
    assert torch.equal(a[:, 1], x[:, 31])
    assert torch.equal(a, net.get_action(x[:, :32]))


@pytest.mark.parametrize("mode", ["zero", "track"])
def test_control_uses_no_base_and_roundtrips(mode):
    cfg = mod.candidates(mode)[0]
    net = mod.Strike(None, **cfg)
    assert not net.state_dict()
    restored = mod.load_strike({"actor": {}, "strike": cfg})
    x = torch.zeros(5, 432)
    x[:, 28] = x[:, 16] = 0.2
    a = net.get_action(x)
    assert torch.equal(a, restored.get_action(x))
    assert ((a[:, 1] > 0.9) if mode == "track" else (a[:, 1] == 0)).all()


@pytest.mark.parametrize("steps", [34000, 40000])
def test_unique_launches_no_extra_selection_budget(steps):
    launches = []

    def trial(idx, seed, cap):
        launches.append(seed)
        return {"score": min(idx + 1, cap), "steps": min(101, cap), "timeout": int(cap < 101)}

    winner, decisions, logs = mod.search(1, steps, trial)
    assert len(set(launches)) == len(logs) == len(launches)
    assert sum(row["steps"] for row in logs) == steps
    assert logs[-1]["cut"] and len(logs) - 1 == steps // 101
    assert winner == 11
    assert [len(decision["survivors"]) for decision in decisions] == [6, 3, 2, 1]
    assert all(len(set(d["counts"].values())) == 1 for d in decisions[:-1])
    assert sum(r["candidate"] == winner and not r["cut"] for r in logs) == decisions[-1]["counts"][winner]
    with pytest.raises(ValueError):
        mod.search(0, 40001, trial)


def test_actor_only_checkpoint_and_no_eval_leakage(tmp_path, monkeypatch):
    args = Namespace(root=tmp_path, target="proxy", group="trial", seed=1, steps=34000, lateral="crl")
    base = mod.DirectCRL()
    torch.save({"actor_type": "DirectCRL", "actor": base.state_dict()}, tmp_path / "base.pt")
    calls = []

    def fake_play(policy, cfg, seeds, cap, batch_size):
        calls.append(seeds[0])
        assert len(seeds) == batch_size == 1
        # With matched score across candidates, diagnostics must not affect selection.
        return [{"launch": seeds[0], "steps": cap, "timeout": 1, "score": 17, "hits": policy.threshold}]

    monkeypatch.setattr(mod, "play", fake_play)
    mod.train(args)
    out = tmp_path / "runs/trial/proxy_strike_1"
    record = json.loads((out / "result.json").read_text())
    assert record["winner"] == 0
    assert record["steps"] == len(calls) * 250 == args.steps
    assert [r["seed"] for r in record["episodes"]] == calls
    ckpt = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
    assert set(ckpt) == {"strike", "actor", "step", "config"}
    assert all(
        torch.equal(v, base.state_dict()[k]) for k, v in mod.load_strike(ckpt).base.state_dict().items()
    )
    mod.train(args)
    assert len(calls) * 250 == args.steps
