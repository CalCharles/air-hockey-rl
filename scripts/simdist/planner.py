"""Agents for batched rollouts: SimDist MPPI (reference: simdist/control/mppi.py), the world
model's base policy alone, and the TD3 expert.

Every agent steps E envs at once: reset(obs (E, 30)) then act(obs (E, 30)) -> (E, 2), and
observe(actions) after the env step so the history buffers see the executed actions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from scripts.simdist.world_model import SimDistWorldModel


@dataclass
class MPPIConfig:
    """SimDist manipulation settings (250 samples, 100 policy, 3 iters, 64 elites, temp 0.4,
    init std 1.0, base std 0.1), adapted to actions bounded in [-1, 1]."""
    num_samples: int = 256
    num_policy_samples: int = 64
    iterations: int = 4
    num_elites: int = 64
    temperature: float = 0.5
    init_std: float = 0.5
    min_std: float = 0.05
    base_act_std: float = 0.1
    momentum: float = 0.0
    discount: float | None = None  # None: the expert's gamma stored with the world model


class HistoryAgent:
    """Keeps the (H+1)-observation / H-action context per env."""

    def __init__(self, model: SimDistWorldModel, device: str):
        self.model, self.device = model.eval(), device
        self.H, self.T = model.cfg.history_length, model.cfg.prediction_length

    def reset(self, obs: np.ndarray):
        o = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        self.obs_hist = o[:, None].repeat(1, self.H + 1, 1)
        self.act_hist = torch.zeros(len(o), self.H, 2, device=self.device)

    def observe(self, actions: np.ndarray, next_obs: np.ndarray):
        a = torch.as_tensor(actions, dtype=torch.float32, device=self.device)
        o = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        self.act_hist = torch.cat([self.act_hist[:, 1:], a[:, None]], 1)
        self.obs_hist = torch.cat([self.obs_hist[:, 1:], o[:, None]], 1)

    def select(self, keep: np.ndarray):
        """Keep only the envs still running (bool mask over the current batch)."""
        k = torch.as_tensor(keep, device=self.device)
        self.obs_hist, self.act_hist = self.obs_hist[k], self.act_hist[k]


class WMPolicyAgent(HistoryAgent):
    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        context, _ = self.model.encode_context(self.obs_hist, self.act_hist)
        return self.model.policy_actions(context)[:, 0].cpu().numpy()


class MPPIAgent(HistoryAgent):
    def __init__(self, model: SimDistWorldModel, device: str, cfg: MPPIConfig, discount: float, seed: int = 0):
        super().__init__(model, device)
        self.cfg, self.discount = cfg, float(cfg.discount if cfg.discount is not None else discount)
        self.gen = torch.Generator(device=device).manual_seed(seed)

    def reset(self, obs: np.ndarray):
        super().reset(obs)
        self.mean = torch.zeros(len(obs), self.T, 2, device=self.device)

    def select(self, keep: np.ndarray):
        super().select(keep)
        self.mean = self.mean[torch.as_tensor(keep, device=self.device)]

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        c, m = self.cfg, self.model
        E, T = self.obs_hist.shape[0], self.T
        context, z = m.encode_context(self.obs_hist, self.act_hist)
        base = m.policy_actions(context)
        noise = torch.randn(E, c.num_policy_samples, T, 2, device=self.device, generator=self.gen)
        policy_acts = (base[:, None] + noise * c.base_act_std).clamp(-1, 1)
        # Warm start from the previous plan shifted by one step (TD-MPC style).
        mean = torch.cat([self.mean[:, 1:], torch.zeros_like(self.mean[:, :1])], 1)
        std = torch.full_like(mean, c.init_std)
        for _ in range(c.iterations):
            eps = torch.randn(E, c.num_samples, T, 2, device=self.device, generator=self.gen)
            acts = torch.cat([(mean[:, None] + std[:, None] * eps).clamp(-1, 1), policy_acts], 1)
            returns = m.rollout_returns(context, z, acts, self.discount)
            elite_r, idx = returns.topk(c.num_elites, dim=1)
            elites = acts.gather(1, idx[:, :, None, None].expand(-1, -1, T, 2))
            w = torch.exp(c.temperature * (elite_r - elite_r.max(1, keepdim=True).values))
            w = (w / w.sum(1, keepdim=True))[:, :, None, None]
            new_mean = (w * elites).sum(1)
            std = (w * (elites - new_mean[:, None]) ** 2).sum(1).sqrt().clamp_min(c.min_std)
            mean = c.momentum * mean + (1 - c.momentum) * new_mean
        self.mean = mean
        return mean[:, 0].clamp(-1, 1).cpu().numpy()


class ExpertAgent:
    """TD3 actor (the sim2sim zero-shot baseline)."""

    def __init__(self, expert):
        self.expert = expert

    def reset(self, obs):
        self.last = np.zeros((len(obs), 2), np.float32)

    def act(self, obs):
        return self.expert.act(np.asarray(obs, np.float32), self.last)

    def observe(self, actions, next_obs):
        self.last = np.asarray(actions, np.float32).copy()

    def select(self, keep):
        self.last = self.last[keep]
