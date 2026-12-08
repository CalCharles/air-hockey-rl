"""Episode storage and (H history, T future) window sampling on the GPU, with sensing augmentation.

Storage (one .npz): per-episode concatenation of
  obs (sum(L_e + 1), 30)    every observation incl. the final one
  values (sum(L_e + 1),)    expert value V_e of each observation (0 for target data)
  actions (sum L_e, 2), rewards (sum L_e,), expert (sum L_e,) bool
  ep_len (E,), ep_terminated (E,) bool
Windows are allowed to start anywhere: history before the episode start repeats o_0 with zero
actions (what the env reports after reset), future steps past the end are masked with `valid`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

PADDLE, PUCK = slice(0, 15), slice(15, 30)


class EpisodeStore:
    def __init__(self):
        self.obs, self.values, self.actions, self.rewards, self.expert = [], [], [], [], []
        self.ep_len, self.ep_terminated = [], []

    def add(self, obs, actions, rewards, terminated, values=None, expert=None):
        obs = np.asarray(obs, np.float32)
        L = len(actions)
        if len(obs) != L + 1:
            raise ValueError(f"need L+1 observations, got {len(obs)} for {L} actions")
        self.obs.append(obs)
        self.actions.append(np.asarray(actions, np.float32).reshape(L, 2))
        self.rewards.append(np.asarray(rewards, np.float32).reshape(L))
        self.values.append(np.zeros(L + 1, np.float32) if values is None else np.asarray(values, np.float32))
        self.expert.append(np.zeros(L, bool) if expert is None else np.asarray(expert, bool))
        self.ep_len.append(L)
        self.ep_terminated.append(bool(terminated))

    def extend(self, other: "EpisodeStore"):
        for k in ("obs", "values", "actions", "rewards", "expert", "ep_len", "ep_terminated"):
            getattr(self, k).extend(getattr(other, k))

    def __len__(self):
        return len(self.ep_len)

    @property
    def num_steps(self):
        return int(sum(self.ep_len))

    def arrays(self) -> dict:
        return {
            "obs": np.concatenate(self.obs), "values": np.concatenate(self.values),
            "actions": np.concatenate(self.actions), "rewards": np.concatenate(self.rewards),
            "expert": np.concatenate(self.expert),
            "ep_len": np.asarray(self.ep_len, np.int64), "ep_terminated": np.asarray(self.ep_terminated, bool),
        }

    def save(self, path, meta: dict | None = None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **self.arrays(), meta=json.dumps(meta or {}))

    @classmethod
    def load(cls, path) -> tuple["EpisodeStore", dict]:
        with np.load(path, allow_pickle=False) as npz:
            blob = {k: npz[k] for k in npz.files}  # each npz[k] access re-reads the whole array
        store = cls()
        o0 = s0 = 0
        for L, term in zip(blob["ep_len"], blob["ep_terminated"]):
            L = int(L)
            store.add(blob["obs"][o0:o0 + L + 1], blob["actions"][s0:s0 + L], blob["rewards"][s0:s0 + L],
                      bool(term), blob["values"][o0:o0 + L + 1], blob["expert"][s0:s0 + L])
            o0 += L + 1
            s0 += L
        return store, json.loads(str(blob["meta"]))


class WindowSampler:
    """Samples training windows from a set of episodes held on `device`."""

    def __init__(self, store: EpisodeStore, H: int, T: int, device: str, episode_ids=None):
        arr = store.arrays()
        ep_len = arr["ep_len"]
        ids = np.arange(len(ep_len)) if episode_ids is None else np.asarray(episode_ids)
        obs_start = np.concatenate([[0], np.cumsum(ep_len + 1)[:-1]])
        step_start = np.concatenate([[0], np.cumsum(ep_len)[:-1]])
        self.H, self.T, self.device = H, T, device
        t = lambda x, dt=torch.float32: torch.as_tensor(x, dtype=dt, device=device)
        self.obs, self.values = t(arr["obs"]), t(arr["values"])
        self.actions, self.rewards = t(arr["actions"]), t(arr["rewards"])
        self.expert = t(arr["expert"], torch.bool)
        self.ep_len = t(ep_len, torch.long)
        self.ep_term = t(arr["ep_terminated"], torch.bool)
        self.obs_start, self.step_start = t(obs_start, torch.long), t(step_start, torch.long)
        steps_ep = np.concatenate([np.full(ep_len[e], e) for e in ids]) if len(ids) else np.zeros(0, int)
        steps_t = np.concatenate([np.arange(ep_len[e]) for e in ids]) if len(ids) else np.zeros(0, int)
        self.step_ep, self.step_t = t(steps_ep, torch.long), t(steps_t, torch.long)
        self.num_windows = len(steps_ep)

    def sample(self, batch_size: int, generator: torch.Generator | None = None) -> dict:
        idx = torch.randint(0, self.num_windows, (batch_size,), device=self.device, generator=generator)
        return self.windows(idx)

    def windows(self, idx: torch.Tensor) -> dict:
        H, T = self.H, self.T
        e, t0 = self.step_ep[idx], self.step_t[idx]
        L = self.ep_len[e][:, None]
        o_start, s_start = self.obs_start[e][:, None], self.step_start[e][:, None]

        def obs_at(tau):
            return self.obs[o_start + tau.clamp(min=0).minimum(L)]

        def act_at(tau):
            ok = (tau >= 0) & (tau < L)
            a = self.actions[s_start + tau.clamp(min=0).minimum(L - 1)]
            return a * ok[..., None], ok

        hist = t0[:, None] + torch.arange(-H, 1, device=self.device)
        act_hist, _ = act_at(hist[:, :-1])
        fut = t0[:, None] + torch.arange(T, device=self.device)
        fut_acts, valid = act_at(fut)
        steps = s_start + fut.minimum(L - 1)
        return {
            "obs_hist": obs_at(hist), "act_hist": act_hist,
            "fut_acts": fut_acts, "fut_obs": obs_at(fut + 1),
            "rewards": self.rewards[steps] * valid, "values": self.values[o_start + (fut + 1).minimum(L)],
            "dones": (fut == L - 1) & self.ep_term[e][:, None], "valid": valid,
            "expert": self.expert[steps] & valid,
        }


# ---- sensing augmentation (encoder robustness; SimDist adds per-observation noise) ----------
def _frames(obs):
    return obs.reshape(*obs.shape[:-1], 10, 3)


def half_step_history(obs: torch.Tensor) -> torch.Tensor:
    """Re-time a once-per-step 5-frame history (t-4..t) to the original sim's contract.

    With the 25 ms observation delay and legacy history sampling (commit 94acd81), the 5
    frames are 25 ms apart and the newest is 25 ms stale: [m(t-3,t-2), t-2, m(t-2,t-1), t-1,
    m(t-1,t)] with m the midpoint (verified against the env, error only at contacts).
    """
    f = _frames(obs)
    out = torch.empty_like(f)
    for obj in (slice(0, 5), slice(5, 10)):
        g = f[..., obj, :]
        mid = lambda a, b: torch.cat([(g[..., a, :2] + g[..., b, :2]) / 2,
                                      torch.maximum(g[..., a, 2:], g[..., b, 2:])], -1)
        out[..., obj, :] = torch.stack([mid(1, 2), g[..., 2, :], mid(2, 3), g[..., 3, :], mid(3, 4)], dim=-2)
    return out.reshape(obs.shape)


def augment_batch(batch: dict, *, p_half_step: float, p_noise: float, noise_std: float,
                  p_occlusion: float, occlusion_rate: float, generator=None) -> dict:
    """In place. Half-step re-timing hits inputs and latent targets alike (it is the observation
    contract); puck noise / occlusion only hit the inputs (targets stay clean, as in SimDist)."""
    dev = batch["obs_hist"].device
    B = batch["obs_hist"].shape[0]
    rnd = lambda *s: torch.rand(*s, device=dev, generator=generator)
    if p_half_step > 0:
        m = rnd(B) < p_half_step
        if m.any():
            batch["obs_hist"][m] = half_step_history(batch["obs_hist"][m])
            batch["fut_obs"][m] = half_step_history(batch["fut_obs"][m])
    obs = batch["obs_hist"]
    f = _frames(obs)
    if p_noise > 0:
        m = (rnd(B) < p_noise).float().view(B, 1, 1, 1)
        noise = torch.randn(f[..., 5:, :2].shape, device=dev, generator=generator) * noise_std
        f[..., 5:, :2] += noise * m
    if p_occlusion > 0:
        m = (rnd(B) < p_occlusion).view(B, 1, 1)
        occ = (rnd(*f.shape[:-2], 5) < occlusion_rate) & m
        occ[..., 0] = False  # an occluded frame holds the last visible (previous) frame
        for j in range(1, 5):
            o = occ[..., j]
            f[..., 5 + j, :2] = torch.where(o[..., None], f[..., 5 + j - 1, :2], f[..., 5 + j, :2])
            f[..., 5 + j, 2] = torch.where(o, torch.ones_like(f[..., 5 + j, 2]), f[..., 5 + j, 2])
    batch["obs_hist"] = f.reshape(obs.shape)
    return batch
