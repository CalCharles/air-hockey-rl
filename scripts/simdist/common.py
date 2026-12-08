"""Shared helpers: env construction, the source / target sim configs, TD3 expert loading."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from airhockey import AirHockeyEnv
from scripts.td3.eval_utils import build_policy_env_view, load_policy_for_evaluation
from scripts.td3.helper.juggle_counter import count_juggles_from_arrays
from scripts.td3.helper.q_network import TD3QNetwork
from scripts.td3.helper.td3_graphed_update import h_inverse

# Clean sustained-juggling sim (the source) and the original sysid-v2 hist4 sim of
# commit 94acd81 (the target). The env code at HEAD reproduces 94acd81's Box2D when
# `history_sample_once_per_step` is absent/false (the only Box2D change since then).
SOURCE_CONFIG = "configs/new_juggle/sustained/clean_upper.yaml"
TARGET_CONFIG = "configs/new_juggle/sysid_v2_hist4.yaml"
WARM_START_ACTOR = "latest_models/canonical/hist2_motion0_v2"

OBS_DIM, ACT_DIM = 30, 2


def load_air_hockey_config(path: str | Path) -> dict:
    data = yaml.safe_load(Path(path).read_text())
    return copy.deepcopy(data["air_hockey"] if "air_hockey" in data else data)


def episode_config(base: dict, *, seed: int, max_timesteps: int, domain_random: bool = False) -> dict:
    cfg = copy.deepcopy(base)
    cfg["seed"] = int(seed)
    cfg["max_timesteps"] = int(max_timesteps)
    cfg["simulator_params"]["seed"] = int(seed)
    if domain_random:
        if not cfg.get("random_variables"):
            raise ValueError("domain_random requested but the config has no random_variables")
        cfg["domain_random"] = True
    return cfg


def make_env(cfg: dict, seed: int):
    random.seed(seed)
    np.random.seed(seed)
    env = AirHockeyEnv(copy.deepcopy(cfg))
    obs, _ = env.reset(seed=seed)
    return env, np.asarray(obs, dtype=np.float32)


class Expert:
    """A TD3 checkpoint: deterministic actor and (optionally) the twin critics as V(s) = min Q(s, pi(s))."""

    def __init__(self, ckpt_dir: str | Path, *, with_critic: bool = True, device: str = "cpu"):
        ckpt_dir = Path(ckpt_dir)
        args = yaml.safe_load((ckpt_dir / "args.yaml").read_text())
        self.dir = ckpt_dir
        self.device = device
        self.use_last_action = bool(args.get("use_last_action_in_policy_state", True))
        self.h_eps = float(args.get("h_transform_eps", 1e-3))
        self.gamma = float(args.get("gamma", 0.99))
        view = build_policy_env_view(SimpleNamespace(
            single_observation_space=SimpleNamespace(shape=(OBS_DIM,)),
            single_action_space=_box_action_space(),
        ), self.use_last_action)
        self.actor = load_policy_for_evaluation(
            str(ckpt_dir / "model.pth"), view, 1,
            int(args["agent_hidden_layer_size"]), int(args["agent_num_hidden_layers"]),
        ).to(device)
        self.critics = []
        if with_critic:
            for name in ("qf1.pth", "qf2.pth"):
                q = TD3QNetwork(OBS_DIM, ACT_DIM, int(args["q_hidden_layer_size"]), int(args["q_num_hidden_layers"]))
                q.load_state_dict(torch.load(ckpt_dir / name, map_location="cpu", weights_only=False))
                self.critics.append(q.to(device).eval())

    def _policy_input(self, obs: torch.Tensor, last_action: torch.Tensor) -> torch.Tensor:
        return torch.cat([obs, last_action], dim=-1) if self.use_last_action else obs

    @torch.no_grad()
    def act(self, obs: np.ndarray, last_action: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(-1, OBS_DIM)
        a = torch.as_tensor(last_action, dtype=torch.float32, device=self.device).reshape(-1, ACT_DIM)
        out = self.actor(self._policy_input(o, a)).cpu().numpy()
        return np.clip(out.reshape(np.shape(last_action)), -1.0, 1.0)

    @torch.no_grad()
    def value(self, obs: np.ndarray, last_action: np.ndarray, batch: int = 65536) -> np.ndarray:
        """Expert value V_e(o) = min_i h^-1(Q_i(o, pi_e(o, a_prev))) in reward units."""
        if not self.critics:
            raise ValueError("Expert loaded without critics")
        out = []
        for i in range(0, len(obs), batch):
            o = torch.as_tensor(obs[i:i + batch], dtype=torch.float32, device=self.device)
            a = torch.as_tensor(last_action[i:i + batch], dtype=torch.float32, device=self.device)
            pi = self.actor(self._policy_input(o, a)).clamp(-1, 1)
            q = torch.stack([h_inverse(c(o, pi), eps=self.h_eps).view(-1) for c in self.critics]).min(0).values
            out.append(q.cpu().numpy())
        return np.concatenate(out).astype(np.float32)


def _box_action_space():
    import gymnasium as gym
    return gym.spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)


def juggle_stats(next_obs: np.ndarray) -> tuple[int, int]:
    obs = np.asarray(next_obs).reshape(-1, OBS_DIM)
    counts = count_juggles_from_arrays(obs[:, 12:14], obs[:, 27:29], obs[:, 29])
    return int(counts.n_contacts), int(counts.n_juggles)


def mean_se(values) -> tuple[float, float]:
    x = np.asarray(values, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))) if len(x) > 1 else 0.0
