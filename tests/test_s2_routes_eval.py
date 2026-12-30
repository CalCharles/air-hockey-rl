"""Matched S2 evaluation uses the same unshaped episodes as the sustained oracle."""

import csv
import hashlib

import numpy as np
import pytest
import torch

from scripts.ceiling import s2_sustained_eval as reference
from scripts.goal_conditioned_rl import s2_routes_eval as routes
from scripts.goal_conditioned_rl.crl_env import window_step_features
from scripts.goal_conditioned_rl.s2_routes import Routes


class Constant(torch.nn.Module):
    def __init__(self, command=(0.0, 0.0)):
        super().__init__()
        self.command = torch.tensor(command)

    def get_action(self, x):
        assert x.shape[1] == 432
        return self.command.expand(len(x), 2)

    def act(self, obs, last):
        return self.command.numpy()

    def reset(self, obs):
        pass


@pytest.mark.parametrize("target", ["s2_0", "proxy"])
def test_batched_and_single_episodes_match_reference(target):
    policy = Constant()
    cfg = routes.eval_config(target, 250)
    assert cfg == reference.eval_config(target, 250)
    launches = range(12_000_003, 12_000_007)
    single = routes.play(policy, cfg, launches, 250, 1)
    batched = routes.play(policy, cfg, launches, 250, 3)
    assert sorted(batched, key=lambda row: row["launch"]) == single
    for row in single:
        expected = reference.episode(policy, cfg, row["launch"], 250)
        for k in ("launch", "steps", "hits", "contact_steps", "end"):
            assert row[k] == expected[k]
        assert row["returns"] == expected["sent_back"]
        assert row["score"] == expected["reward"]


def test_terminal_on_final_step_is_loss():
    def episode(cap):
        return routes.play(Constant(), routes.eval_config("s2_0", cap), [12_000_000], cap, 1)[0]

    original = episode(250)
    assert not original["timeout"]
    assert episode(original["steps"]) == original
    assert episode(original["steps"] - 1)["timeout"] == 1


def test_observations_are_delayed_but_history_keeps_issued_commands():
    cfg = routes.eval_config("s2_2", 4)
    command = np.array([1, -0.25], np.float32)
    states = []
    for action in (command, np.zeros(2, np.float32)):
        launch = routes._episode(cfg, 12_000_003, 4)
        initial = next(launch)
        assert not initial[30:32].any()
        prefix = np.r_[window_step_features(initial), 0, 0]
        np.testing.assert_array_equal(initial[32:].reshape(50, 8), np.tile(prefix, (50, 1)))
        first = launch.send(action)
        np.testing.assert_array_equal(first[30:32], action)
        np.testing.assert_array_equal(first[-8:], np.r_[window_step_features(initial), action])
        second = launch.send(action)
        states.append((first[:30], second[:30]))
        launch.close()
    np.testing.assert_array_equal(states[0], states[1])
    row = routes.play(Constant(command), cfg, [12_000_003], 4, 1)[0]
    assert row["action_abs"] == 0.625
    assert row["action_delta"] == 0.625 / 4
    assert row["saturation"] == 0.5


def test_worker_count_does_not_change_csv(tmp_path):
    actor = Routes(None, "scratch")
    checkpoint = tmp_path / "policy.pt"
    torch.save({"route": actor.config, "actor": actor.state_dict()}, checkpoint)
    launch = 12_000_000
    a = tmp_path / "serial.csv"
    b = tmp_path / "parallel.csv"
    routes.evaluate(checkpoint, "s2_3", launch, 5, 1, a, cap=32)
    routes.evaluate(checkpoint, "s2_3", launch, 5, 2, b, cap=32)
    assert a.read_bytes() == b.read_bytes()
    with b.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["launch"]) for r in rows] == list(range(launch, launch + 5))
    assert len({r["initial_obs_sha256"] for r in rows}) == 5
    assert {r["checkpoint_sha256"] for r in rows} == {hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def test_additional_targets_are_disjoint_and_drawn_from_id_ranges():
    import random

    from scripts.goal_conditioned_rl.s2_routes import TARGETS

    rng = random.Random(routes.CHECK["seed"])
    for target, params in routes.CHECK["targets"].items():
        assert params == {k: rng.uniform(*bounds) for k, bounds in routes.SPLIT["id_ranges"].items()}
        assert TARGETS[target] == params
        assert all(params not in subset["targets"].values() for subset in routes.SPLIT["settings"].values())
        sim = routes.eval_config(target, 250)["simulator_params"]
        assert all(sim[k] == v for k, v in params.items())
