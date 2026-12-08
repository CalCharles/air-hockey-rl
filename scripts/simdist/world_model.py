"""SimDist latent world model (PyTorch port of simdist/modeling/{models,encoders,losses}.py).

Structure follows the reference QuadrupedWorldModel, with the height-map encoder removed (our
observation is the 30-dim two-object history) and the command inputs removed (single task):

  encoder      E(o_t) -> z_t                     (obs MLP -> latent MLP)
  history      [E_obs(o_{t-H..t-1}), a_{t-H..t-1}] interleaved tokens + z_t  = context
  dynamics     causal transformer decoder: queries a_t..a_{t+T-1}, cross-attends the
               context -> z_{t+1..t+T} in one chunked pass
  reward       bidirectional transformer over [z_{t..t+T-1}, a] -> r_t..r_{t+T-1}
  value        bidirectional transformer over z_{t+1..t+T}      -> V_e(o_{t+1..t+T})
  done         (ours, not in SimDist) same as value              -> P(episode ends at step k)
  policy       causal transformer decoder from the context      -> a_t..a_{t+T-1} (BC on expert)

Losses (SimDist WorldModelLoss): latent consistency against stop-gradient encodings of the
future observations, reward / value MSE on scaled labels, BC on expert-flagged actions up to
the first non-expert step, plus BCE on `done`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WorldModelConfig:
    obs_dim: int = 30
    act_dim: int = 2
    history_length: int = 5      # H past steps (each obs already holds 5 frames)
    prediction_length: int = 10  # T future steps (0.5 s at 20 Hz)
    latent_dim: int = 128
    heads: int = 4
    mlp_factor: int = 4
    encoder_layers: int = 2
    dynamics_layers: int = 2
    head_layers: int = 1
    policy_layers: int = 2
    mlp_dropout: float = 0.1
    attention_dropout: float = 0.0  # SimDist 0.05; the dropout fused-attention backward is ~2x slower on sm75
    use_done_head: bool = True
    loss_weights: dict = field(default_factory=lambda: {
        "latent_dynamics": 1.0, "reward": 1.0, "value": 1.0, "action": 4.0, "done": 1.0})

    def to_dict(self) -> dict:
        return asdict(self)


class MLP(nn.Module):
    """Linear-LayerNorm-Mish blocks; `deterministic=True` skips dropout (SimDist's latent targets)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, layers: int, dropout: float):
        super().__init__()
        dims = [in_dim] + [hidden] * layers
        self.blocks = nn.ModuleList(nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.Mish())
                                    for a, b in zip(dims[:-1], dims[1:]))
        self.out = nn.Linear(dims[-1], out_dim)
        self.dropout = dropout

    def forward(self, x, deterministic: bool = False):
        for block in self.blocks:
            x = F.dropout(block(x), self.dropout, self.training and not deterministic)
        return self.out(x)


class Scaler(nn.Module):
    """Standardizes observations and reward / value labels with dataset statistics (SimDist scaler)."""

    def __init__(self, obs_dim: int):
        super().__init__()
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("rew_mean", torch.zeros(()))
        self.register_buffer("rew_std", torch.ones(()))
        self.register_buffer("val_mean", torch.zeros(()))
        self.register_buffer("val_std", torch.ones(()))

    def fit(self, obs, rewards, values):
        self.obs_mean.copy_(obs.mean(0))
        self.obs_std.copy_(obs.std(0).clamp_min(1e-2))
        self.rew_mean.copy_(rewards.mean())
        self.rew_std.copy_(rewards.std().clamp_min(1e-3))
        self.val_mean.copy_(values.mean())
        self.val_std.copy_(values.std().clamp_min(1e-3))

    def obs(self, x):
        return (x - self.obs_mean) / self.obs_std


def _decoder(cfg: WorldModelConfig, layers: int) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(cfg.latent_dim, cfg.heads, cfg.latent_dim * cfg.mlp_factor,
                                       dropout=cfg.attention_dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(cfg.latent_dim))


def _encoder(cfg: WorldModelConfig, layers: int) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(cfg.latent_dim, cfg.heads, cfg.latent_dim * cfg.mlp_factor,
                                       dropout=cfg.attention_dropout, activation="gelu",
                                       batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(cfg.latent_dim), enable_nested_tensor=False)


class SimDistWorldModel(nn.Module):
    def __init__(self, cfg: WorldModelConfig):
        super().__init__()
        self.cfg = cfg
        d, H, T = cfg.latent_dim, cfg.history_length, cfg.prediction_length
        hid = d * 2
        self.scaler = Scaler(cfg.obs_dim)
        # encoder (frozen at adaptation)
        self.obs_proj = MLP(cfg.obs_dim, hid, d, cfg.encoder_layers, cfg.mlp_dropout)
        self.latent_mlp = MLP(d, hid, d, cfg.encoder_layers, cfg.mlp_dropout)
        self.act_proj = nn.Linear(cfg.act_dim, d)
        self.temporal_enc = nn.Parameter(torch.randn(H + 1, d) * 0.02)
        self.type_enc = nn.Parameter(torch.randn(3, d) * 0.02)
        # dynamics (the only part finetuned at adaptation)
        self.fut_acts_embed = nn.Linear(cfg.act_dim, d)
        self.fut_pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.dynamics = _decoder(cfg, cfg.dynamics_layers)
        # reward / value / done heads
        self.reward_emb = nn.Linear(d + cfg.act_dim, d)
        self.reward_pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.reward = _encoder(cfg, cfg.head_layers)
        self.reward_dec = nn.Linear(d, 1)
        self.value_emb = nn.Linear(d, d)
        self.value_pos = nn.Parameter(torch.randn(T, d) * 0.02)
        self.value = _encoder(cfg, cfg.head_layers)
        self.value_dec = nn.Linear(d, 1)
        if cfg.use_done_head:
            self.done_emb = nn.Linear(d, d)
            self.done_pos = nn.Parameter(torch.randn(T, d) * 0.02)
            self.done = _encoder(cfg, cfg.head_layers)
            self.done_dec = nn.Linear(d, 1)
        # base policy (proposal distribution for MPPI)
        self.policy_queries = nn.Parameter(torch.randn(T, d) * 0.02)
        self.policy = _decoder(cfg, cfg.policy_layers)
        self.policy_dec = nn.Linear(d, cfg.act_dim)
        self.register_buffer("causal_mask", torch.triu(torch.full((T, T), float("-inf")), diagonal=1))

    # ---- encoding -------------------------------------------------------------------------
    def encode_latent(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        x = self.obs_proj(self.scaler.obs(obs), deterministic)
        return self.latent_mlp(x, deterministic)

    def encode_context(self, obs_hist: torch.Tensor, act_hist: torch.Tensor):
        """obs_hist (B, H+1, obs), act_hist (B, H, act) -> context (B, 2H+1, d), z_t (B, d)."""
        B, H = act_hist.shape[0], self.cfg.history_length
        hist = self.obs_proj(self.scaler.obs(obs_hist[:, :-1])) + self.temporal_enc[:-1] + self.type_enc[0]
        acts = self.act_proj(act_hist) + self.temporal_enc[:-1] + self.type_enc[1]
        z = self.encode_latent(obs_hist[:, -1])
        z_tok = z + self.temporal_enc[-1] + self.type_enc[2]
        inter = torch.stack([hist, acts], dim=2).reshape(B, 2 * H, -1)
        return torch.cat([inter, z_tok[:, None]], dim=1), z

    # ---- heads ----------------------------------------------------------------------------
    def predict_latents(self, context: torch.Tensor, fut_acts: torch.Tensor) -> torch.Tensor:
        q = self.fut_acts_embed(fut_acts) + self.fut_pos
        return self.dynamics(q, context, tgt_mask=self.causal_mask, tgt_is_causal=True)

    def heads(self, z: torch.Tensor, latents: torch.Tensor, fut_acts: torch.Tensor) -> dict:
        z_prev = torch.cat([z[:, None], latents[:, :-1]], dim=1)
        rew = self.reward_dec(self.reward(self.reward_emb(torch.cat([z_prev, fut_acts], -1)) + self.reward_pos)).squeeze(-1)
        val = self.value_dec(self.value(self.value_emb(latents) + self.value_pos)).squeeze(-1)
        out = {"rewards": rew, "values": val}
        if self.cfg.use_done_head:
            out["done_logits"] = self.done_dec(self.done(self.done_emb(latents) + self.done_pos)).squeeze(-1)
        return out

    def policy_actions(self, context: torch.Tensor) -> torch.Tensor:
        q = self.policy_queries.expand(context.shape[0], -1, -1)
        return torch.tanh(self.policy_dec(self.policy(q, context, tgt_mask=self.causal_mask, tgt_is_causal=True)))

    def forward(self, obs_hist, act_hist, fut_acts) -> dict:
        context, z = self.encode_context(obs_hist, act_hist)
        latents = self.predict_latents(context, fut_acts)
        out = self.heads(z, latents, fut_acts)
        out.update(latents=latents, actions=self.policy_actions(context), z=z)
        return out

    # ---- planning -------------------------------------------------------------------------
    @torch.no_grad()
    def rollout_returns(self, context: torch.Tensor, z: torch.Tensor, fut_acts: torch.Tensor,
                        discount: float) -> torch.Tensor:
        """Discounted return of each candidate chunk, in reward units.

        context (E, L, d), z (E, d), fut_acts (E, N, T, act) -> (E, N).
        R = sum_k g^k s_k r_k + g^T s_T V_T, with s_k the predicted probability the episode is
        still running before step k (1 without the done head).
        """
        E, N, T, _ = fut_acts.shape
        ctx = context[:, None].expand(-1, N, -1, -1).reshape(E * N, *context.shape[1:])
        zz = z[:, None].expand(-1, N, -1).reshape(E * N, -1)
        acts = fut_acts.reshape(E * N, T, -1)
        latents = self.predict_latents(ctx, acts)
        out = self.heads(zz, latents, acts)
        s = self.scaler
        rew = out["rewards"] * s.rew_std + s.rew_mean
        val = out["values"] * s.val_std + s.val_mean
        disc = discount ** torch.arange(T, device=acts.device, dtype=rew.dtype)
        if "done_logits" in out:
            p_done = torch.sigmoid(out["done_logits"])
            alive_after = torch.cumprod(1 - p_done, dim=1)
            alive_before = torch.cat([torch.ones_like(alive_after[:, :1]), alive_after[:, :-1]], 1)
        else:
            alive_before = alive_after = torch.ones_like(rew)
        ret = (rew * alive_before * disc).sum(1) + discount ** T * alive_after[:, -1] * val[:, -1]
        return ret.view(E, N)


def world_model_loss(model: SimDistWorldModel, batch: dict, weights: dict | None = None):
    """batch: obs_hist, act_hist, fut_acts, fut_obs (B,T,obs), rewards, values, dones, valid, expert (B,T)."""
    weights = weights or model.cfg.loss_weights
    out = model(batch["obs_hist"], batch["act_hist"], batch["fut_acts"])
    valid = batch["valid"].float()
    n_valid = valid.sum().clamp_min(1.0)
    with torch.no_grad():
        target = model.encode_latent(batch["fut_obs"], deterministic=True)
    s = model.scaler
    losses = {
        "latent_dynamics": (((out["latents"] - target) ** 2).mean(-1) * valid).sum() / n_valid,
        "reward": (((out["rewards"] - (batch["rewards"] - s.rew_mean) / s.rew_std) ** 2) * valid).sum() / n_valid,
        "value": (((out["values"] - (batch["values"] - s.val_mean) / s.val_std) ** 2) * valid).sum() / n_valid,
    }
    act_mask = torch.cumprod(batch["expert"].float() * valid, dim=1)
    losses["action"] = (((out["actions"] - batch["fut_acts"]) ** 2).mean(-1) * act_mask).sum() / act_mask.sum().clamp_min(1.0)
    if "done_logits" in out:
        bce = F.binary_cross_entropy_with_logits(out["done_logits"], batch["dones"].float(), reduction="none")
        losses["done"] = (bce * valid).sum() / n_valid
    total = sum(weights.get(k, 0.0) * v for k, v in losses.items())
    return total, {k: v.detach() for k, v in losses.items()}


def dynamics_parameters(model: SimDistWorldModel, trainable: list[str]):
    """Parameters whose name starts with one of `trainable` (SimDist finetunes `dynamics` only)."""
    names = [n for n, _ in model.named_parameters() if any(n == t or n.startswith(t + ".") for t in trainable)]
    if not names:
        raise ValueError(f"No parameters match {trainable}")
    return [p for n, p in model.named_parameters() if n in names], names


def save_world_model(path, model: SimDistWorldModel, meta: dict):
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict(), "meta": meta}, path)


def load_world_model(path, device="cpu"):
    blob = torch.load(path, map_location=device, weights_only=False)
    model = SimDistWorldModel(WorldModelConfig(**blob["config"])).to(device)
    model.load_state_dict(blob["state_dict"])
    return model, blob.get("meta", {})


def lr_lambda(warmup: int, total: int, end_ratio: float):
    def f(step):
        if step < warmup:
            return (step + 1) / warmup
        p = min(1.0, (step - warmup) / max(1, total - warmup))
        return end_ratio + (1 - end_ratio) * 0.5 * (1 + math.cos(math.pi * p))
    return f
