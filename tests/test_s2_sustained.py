"""Checks for the archived cap-7000 oracle. No training GPU or archived weights required."""

from unittest.mock import patch

import numpy as np
import pytest
import torch
import yaml

from scripts.analysis.new_sim_eval import run_episode
from scripts.ceiling import s2_sustained as oracle
from scripts.ceiling import s2_sustained_eval as scoring
from scripts.ceiling.s2_sustained_report import survival


@pytest.mark.parametrize("seed", range(5))
def test_only_target_physics_changes(seed):
    reference = oracle.RECORDED / f"seed{seed}"
    args, base = oracle.recipe("proxy", seed)
    assert base == oracle.load(reference / "config.yaml")
    assert args["seed"] == seed and args["actor_updates_per_iteration"] == 2
    assert args["shape_edge_term_margin"] == 0.03
    original = base["air_hockey"]["simulator_params"]
    assert original["paddle_damping"] == 17
    for target, changes in oracle.PHYSICS.items():
        actual, config = oracle.recipe(target, seed)
        assert actual == args
        env = config["air_hockey"]
        assert env == dict(base["air_hockey"], simulator_params=original | changes)
        assert scoring.eval_config(target, 10_000)["simulator_params"] == env["simulator_params"]


def test_reject_changed_defaults_and_damping(tmp_path):
    job = oracle.prepare(tmp_path, "s2_0", 0)
    assert oracle.prepare(tmp_path, "s2_0", 0) == job
    settings = oracle.load(oracle.RECORDED / "seed0/args_actor_training.yaml")
    (job / "args.yaml").write_text(yaml.safe_dump(settings))
    sim = oracle.load(job / "sim.yaml")
    (job / "config.yaml").write_text(yaml.safe_dump(sim))
    oracle.validate_effective(job, "s2_0", 0)
    with pytest.raises(ValueError):
        oracle.validate_effective(job, "proxy", 0)
    settings["shape_weak_vmin"] = 0.0
    (job / "args.yaml").write_text(yaml.safe_dump(settings))
    with pytest.raises(ValueError, match="shape_weak_vmin"):
        oracle.validate_effective(job, "s2_0", 0)


def test_historical_stop_rules(tmp_path):
    for m, ok, learned, reason in [
        (5, True, True, "converged"),
        (7, False, False, None),
        (9, False, False, "low_return"),
        (13, False, True, None),
        (14.9, False, True, "budget"),
    ]:
        with patch.object(oracle.historical, "convergence", return_value=(ok, {"took_off": learned})):
            assert oracle.decision(tmp_path, int(m * 1e6))["stop"] == reason
    with patch.object(oracle.historical, "convergence", return_value=(False, {})):
        with pytest.raises(ValueError, match="Incomplete"):
            oracle.decision(tmp_path, 5_000_000)


def test_exact_swa_window(tmp_path):
    train = tmp_path / "train"
    train.mkdir()
    for name in ("args.yaml", "config.yaml", "rma_meta.json"):
        (train / name).write_text("{}")
    for i in range(29, 52):
        ckpt = train / f"checkpoint_{i * oracle.INTERVAL}"
        ckpt.mkdir()
        torch.save({"x": torch.tensor(float(i if 30 <= i <= 50 else 9999))}, ckpt / "model.pth")
    out = oracle.average(tmp_path, 5_000_000)
    assert out["n"] == 21 and out["window"] == [3_000_000, 5_000_000]
    assert torch.load(tmp_path / "swa/model.pth", weights_only=True)["x"].item() == 40
    assert oracle.average(tmp_path, 5_000_000) == out
    (train / "checkpoint_4000000/model.pth").unlink()
    with pytest.raises(FileNotFoundError):
        oracle.average(tmp_path, 5_000_000)


class FixedAgent:
    def reset(self, obs):
        self.k = 0

    def act(self, obs, last):
        self.k += 1
        return np.array([0.2 * np.sin(self.k / 4), -0.12], np.float32)


@pytest.mark.parametrize("target", ["proxy", "s2_3"])
def test_delayed_evaluation_matches_historical_episode(tmp_path, target):
    cfg = scoring.eval_config(target, 250)
    agent = FixedAgent()
    seed = 9_000_000
    native = run_episode(agent.act, agent.reset, cfg, seed, 250, 2)
    clip = tmp_path / "first.npz"
    result = scoring.episode(agent, cfg, seed, 250, clip)
    assert result["steps"] == native["steps"]
    assert result["reward"] == native["ret"]
    assert result["contact_steps"] == len(native["hits"])
    with np.load(clip) as saved:
        assert len(saved["poses"]) == result["steps"] + 1
        assert saved["events"].sum(axis=0).tolist() == [
            result["hits"],
            result["contact_steps"],
            result["sent_back"],
        ]


def test_terminal_at_cap_is_loss():
    row = dict(cap=250, steps=250, seconds=12.5, hits=3, sent_back=2, reward=88)
    episodes = [dict(row, end="timeout"), dict(row, end="puck_passed_paddle")]
    stats = scoring.summary(episodes)
    assert stats["timeouts"] == 1 and stats["loss_on_last"] == 1
    assert stats["timeout_pct"] == 50 and stats["hits_mean"] == 3
    assert survival(episodes, [0, 249, 250]) == [100, 100, 50]
