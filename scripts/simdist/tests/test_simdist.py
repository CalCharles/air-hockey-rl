"""Unit tests for the SimDist port: .venv/bin/python -m unittest scripts.simdist.tests.test_simdist"""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.simdist.common import TARGET_CONFIG, episode_config, load_air_hockey_config, make_env
from scripts.simdist.data import EpisodeStore, WindowSampler, half_step_history
from scripts.simdist.world_model import (SimDistWorldModel, WorldModelConfig, dynamics_parameters,
                                         world_model_loss)


def _store():
    rng = np.random.default_rng(0)
    s = EpisodeStore()
    for L, term in ((7, True), (12, False)):
        s.add(rng.normal(size=(L + 1, 30)), rng.uniform(-1, 1, (L, 2)), rng.normal(size=L), term,
              rng.normal(size=L + 1), rng.random(L) < 0.5)
    return s


class SimDistTests(unittest.TestCase):
    def test_store_roundtrip(self):
        tmp_path = Path(tempfile.mkdtemp())
        s = _store()
        s.save(tmp_path / "d.npz", {"gamma": 0.99})
        t, meta = EpisodeStore.load(tmp_path / "d.npz")
        assert meta["gamma"] == 0.99 and t.ep_len == s.ep_len
        np.testing.assert_allclose(np.concatenate(t.obs), np.concatenate(s.obs))

    def test_windows_pad_history_and_mask_future(self):
        s = _store()
        w = WindowSampler(s, H=3, T=4, device="cpu")
        b = w.windows(torch.tensor([0, 5]))  # episode 0 (L=7): t=0 and t=5
        obs0 = torch.as_tensor(s.obs[0], dtype=torch.float32)
        # t=0: history repeats o_0, previous actions are zero
        assert torch.allclose(b["obs_hist"][0], obs0[0].expand(4, -1))
        assert torch.all(b["act_hist"][0] == 0)
        # t=5 of L=7: future steps 5, 6 valid, 7, 8 masked; done at the last real step
        assert b["valid"][1].tolist() == [True, True, False, False]
        assert b["dones"][1].tolist() == [False, True, False, False]
        assert torch.allclose(b["fut_obs"][1][1], obs0[7])
        assert torch.allclose(b["obs_hist"][1][-1], obs0[5])

    def test_half_step_history_matches_original_sim(self):
        """The re-timed clean history approximates the target's (obs delay + legacy sampling) history."""
        target = load_air_hockey_config(TARGET_CONFIG)
        target["simulator_params"].update(puck_noise=False, enable_random_occlusions=False,
                                          enable_puck_delay_interpolation=False)
        # Same physics both ways is impossible (the delay splits the step), so check the frame
        # timing on a free-flying puck: compare the target's frames with the re-timed version of
        # the true once-per-step positions recorded in the same target episode.
        env, obs = make_env(episode_config(target, seed=4, max_timesteps=50), 4)
        sim = env.simulator
        true = [np.concatenate([obs[12:15], obs[27:30]])]
        O = [obs]
        for _ in range(12):
            o, *_ = env.step(np.zeros(2, np.float32))
            O.append(np.asarray(o))
            pad = sim._box2d_to_base_coords(sim.paddles["paddle_ego"].position)
            puck = sim._box2d_to_base_coords(next(iter(sim.pucks.values())).position)
            true.append(np.array([pad[0], pad[1], 0, puck[0], puck[1], 0]))
        true = np.asarray(true, np.float32)
        t = 10
        frames = true[t - 4:t + 1]  # (5, 6): step-end states t-4..t
        clean_obs = np.concatenate([frames[:, :3].reshape(-1), frames[:, 3:].reshape(-1)])
        retimed = half_step_history(torch.as_tensor(clean_obs)[None])[0].numpy()
        assert np.abs(retimed[15:30] - O[t][15:30]).max() < 5e-3

    def test_loss_and_dynamics_only_parameters(self):
        cfg = WorldModelConfig(history_length=3, prediction_length=4, latent_dim=32, heads=2)
        m = SimDistWorldModel(cfg)
        b = WindowSampler(_store(), 3, 4, "cpu").sample(16)
        loss, parts = world_model_loss(m, b)
        loss.backward()
        assert set(parts) == {"latent_dynamics", "reward", "value", "action", "done"}
        params, names = dynamics_parameters(m, ["dynamics"])
        assert names and all(n.startswith("dynamics.") for n in names)
        assert not any(n.startswith(("obs_proj", "latent_mlp", "reward", "value", "policy")) for n in names)
        ctx, z = m.encode_context(b["obs_hist"][:2], b["act_hist"][:2])
        m.eval()
        r = m.rollout_returns(ctx, z, torch.zeros(2, 5, 4, 2), 0.99)
        assert r.shape == (2, 5)


if __name__ == "__main__":
    unittest.main()
