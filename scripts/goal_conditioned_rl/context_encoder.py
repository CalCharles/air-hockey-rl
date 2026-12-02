"""Dynamics context encoder f_dyn + next-state prediction head g_pred (spec: "Context Encoder (f_dyn) Spec for
Implementation.md", sections 1-9). JAX / flax, used by train_jg0_dr.py.

* f_dyn: a set of T transitions (s, a, s') -> (mu, log_sigma) in R^d. Pre-LayerNorm transformer blocks, NO positional
  embeddings, final LayerNorm, mean pooling over tokens: permutation invariant by construction.
* z = mu + eps * exp(log_sigma), eps ~ N(0, I), shared by every query of the sequence.
* g_pred: GELU + LayerNorm MLP on [s, a, z] -> predicted next-state change.
* Loss: mean over (sequence, query) of the summed squared error, + kl_coef * KL(N(mu, sigma^2) || N(0, I))
  (kl_coef defaults to 0 = the paper's Algorithm 1).

Token and target (deviation from "concatenate s, a, s'", see the precursor notes): s is the 32-dim CRL state
(5-frame history obs + last action). Most of s' is a shifted copy of s plus a_t, so the token carries s, a, the
change of the newest paddle / puck (x, y) frame, Delta = newest(s') - newest(s), scaled by a fixed per-dimension
scale, and the occlusion flags of s'. The target is that scaled Delta (the spec's continuous-task (s' - s) / scale);
the puck target is masked when the puck is occluded in s or s'. In this sim the 3rd entry of each obs triplet is
an OCCLUDED flag (1 = occluded): the puck is occluded ~9 % of the steps, the paddle never.

Buffers: per env instance (one DR parameter set: one lane for one round) the R = round_steps transitions in step
order, rows [0, T) being the reward-free random-action pre-roll from which the acting / critic / eval h is
inferred. The order is only used to find the pre-roll rows; the encoder never sees it.
"""

from __future__ import annotations

from typing import Any, Sequence

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import optax

STATE_DIM, ACTION_DIM, FRAME_DIM = 32, 2, 6
NEWEST = jnp.array([12, 13, 27, 28])  # newest paddle (x, y), newest puck (x, y) in the 32-dim state
PUCK_OCC_S = 29  # occluded flag of the newest puck frame in s
TOKEN_DIM = STATE_DIM + ACTION_DIM + 4 + 2
TARGET_DIM = 4

DEFAULTS = dict(
    context_len=100,          # T: transitions per context (= the pre-roll length)
    n_queries=128,            # held-out queries per sequence
    query_mode="heldout",     # heldout (default) | context (Algorithm 1 as written)
    preroll_context_frac=0.5,  # share of training contexts that are exactly the pre-roll window (rest: random windows)
    query_gap=50,             # held-out queries are >= this many steps away from the context window (no leakage)
    emb_dim=64, layers=2, heads=4, mlp_dim=128,
    latent_dim=150,           # d (paper: 150 for continuous tasks)
    pred_hidden=(256, 256, 256),
    log_std_min=-10.0, log_std_max=2.0,
    lr=1e-4, batch_size=128,
    updates_per_round=2000,   # encoder steps per training phase (interleaved with the CRL updates)
    warmup_updates=2000,      # encoder-only steps before the first CRL training phase
    kl_coef=0.0,
    h_mode="mu",              # what the actor / critic receive: mu (default) | sample
)


def tokens_targets(s, a, sn, inv_scale):
    """s [..., 32], a [..., 2], sn [..., 6] (newest paddle x, y, occ, puck x, y, occ of s') ->
    tokens [..., TOKEN_DIM], targets [..., 4], mask [..., 4]."""
    delta = sn[..., jnp.array([0, 1, 3, 4])] - s[..., NEWEST]
    tgt = delta * inv_scale
    occ = sn[..., jnp.array([2, 5])]
    tok = jnp.concatenate([s, a, tgt, occ], -1)
    paddle_ok = 1.0 - sn[..., 2:3]
    puck_ok = (1.0 - sn[..., 5:6]) * (1.0 - s[..., PUCK_OCC_S:PUCK_OCC_S + 1])
    mask = jnp.concatenate([paddle_ok, paddle_ok, puck_ok, puck_ok], -1)
    return tok, tgt, mask


class Block(nn.Module):
    width: int
    heads: int
    mlp: int

    @nn.compact
    def __call__(self, x):
        y = nn.LayerNorm()(x)
        y = nn.MultiHeadDotProductAttention(num_heads=self.heads, qkv_features=self.width, deterministic=True)(y, y)
        x = x + y
        y = nn.LayerNorm()(x)
        y = nn.Dense(self.width)(nn.gelu(nn.Dense(self.mlp)(y)))
        return x + y


class DynamicsEncoder(nn.Module):
    emb_dim: int
    layers: int
    heads: int
    mlp_dim: int
    latent_dim: int
    log_std_min: float = -10.0
    log_std_max: float = 2.0

    @nn.compact
    def __call__(self, tokens):  # [..., T, F] -> mu, log_std [..., d]
        x = nn.Dense(self.emb_dim)(tokens)  # no positional embedding
        for _ in range(self.layers):
            x = Block(self.emb_dim, self.heads, self.mlp_dim)(x)
        x = nn.LayerNorm()(x).mean(axis=-2)  # mean pooling over the set
        mu = nn.Dense(self.latent_dim)(x)
        log_std = jnp.clip(nn.Dense(self.latent_dim)(x), self.log_std_min, self.log_std_max)
        return mu, log_std


class NextStatePredictor(nn.Module):
    hidden: Sequence[int]
    out_dim: int = TARGET_DIM

    @nn.compact
    def __call__(self, s, a, z):
        x = jnp.concatenate([s, a, z], -1)
        for w in self.hidden:
            x = nn.gelu(nn.LayerNorm()(nn.Dense(w)(x)))
        return nn.Dense(self.out_dim)(x)


class EncoderState(flax.struct.PyTreeNode):
    params: Any
    opt_state: Any
    inv_scale: Any  # [4] fixed target scale (set from the first round's data)
    step: Any


def full_config(overrides: dict | None) -> dict:
    c = dict(DEFAULTS)
    unknown = set(overrides or {}) - set(c)
    if unknown:
        raise ValueError(f"unknown context-encoder fields: {sorted(unknown)}")
    c.update(overrides or {})
    c["pred_hidden"] = tuple(c["pred_hidden"])
    return c


class ContextModel:
    """Holds the two flax modules and the jitted functions. All arrays live on the default device."""

    def __init__(self, cfg: dict):
        self.c = c = full_config(cfg)
        self.enc = DynamicsEncoder(c["emb_dim"], c["layers"], c["heads"], c["mlp_dim"], c["latent_dim"],
                                   c["log_std_min"], c["log_std_max"])
        self.pred = NextStatePredictor(c["pred_hidden"])
        self.tx = optax.adam(c["lr"])
        self.T, self.Q = int(c["context_len"]), int(c["n_queries"])
        self.train_scan = jax.jit(self._train_scan, static_argnames=("n_steps",))
        self.mu_logstd = jax.jit(self._mu_logstd)
        self.h_table = jax.jit(self._h_table)
        self.eval_mse = jax.jit(self._eval_mse, static_argnames=("shift",))

    # ------------------------------------------------------------------------------------------------ init
    def init(self, seed: int, inv_scale=None) -> EncoderState:
        k1, k2 = jax.random.split(jax.random.PRNGKey(seed))
        tok = jnp.zeros((1, self.T, TOKEN_DIM))
        params = dict(enc=self.enc.init(k1, tok)["params"],
                      pred=self.pred.init(k2, jnp.zeros((1, STATE_DIM)), jnp.zeros((1, ACTION_DIM)),
                                          jnp.zeros((1, self.c["latent_dim"])))["params"])
        inv = jnp.ones(TARGET_DIM) if inv_scale is None else jnp.asarray(inv_scale, jnp.float32)
        return EncoderState(params, self.tx.init(params), inv, jnp.asarray(0, jnp.int32))

    # ------------------------------------------------------------------------------------------ primitives
    def _encode(self, params, s, a, sn, inv_scale):
        tok, _, _ = tokens_targets(s, a, sn, inv_scale)
        return self.enc.apply({"params": params["enc"]}, tok)

    def _mu_logstd(self, state, s, a, sn):
        """s [N, T, 32], a [N, T, 2], sn [N, T, 6] -> mu, log_std [N, d]."""
        return self._encode(state.params, s, a, sn, state.inv_scale)

    def _h_table(self, state, buf, key):
        """h for every instance in the buffer from its pre-roll rows [0, T)."""
        T = self.T
        mu, log_std = self._encode(state.params, buf["s"][:, :T], buf["a"][:, :T], buf["sn"][:, :T],
                                   state.inv_scale)
        if self.c["h_mode"] == "sample":
            mu = mu + jax.random.normal(key, mu.shape) * jnp.exp(log_std)
        return jax.lax.stop_gradient(mu)

    def _sample_indices(self, key, n_valid, R, lengths=None, mix=None):
        """Context = a contiguous window of T rows of one instance (the pre-roll window [0, T) with probability
        preroll_context_frac, else a uniformly placed window); queries = rows at least query_gap steps away from
        the window. Random subsets were tried first and leak: a held-out query's s' is then usually another
        context token's s, so the encoder learns trajectory lookup instead of dynamics.

        Optional (adapt_warm_jg0_dr.py; None = the behaviour above): ``lengths`` [I] = filled rows per instance
        (windows and queries stay inside [0, length)); ``mix`` = (lo_a, n_a, lo_b, n_b, frac_b): instance drawn
        uniformly from [lo_b, lo_b + n_b) with probability frac_b, else from [lo_a, lo_a + n_a) (n_valid unused)."""
        B, T, Q, gap = int(self.c["batch_size"]), self.T, self.Q, int(self.c["query_gap"])
        assert R - T - 2 * gap >= 1, "round_steps too short for context_len + 2 * query_gap"
        k1, k2, k3, k4 = jax.random.split(key, 4)
        if mix is None:
            inst = jax.random.randint(k1, (B,), 0, n_valid)
        else:
            lo_a, n_a, lo_b, n_b, frac_b = mix
            ka, kb, kc = jax.random.split(k1, 3)
            inst = jnp.where(jax.random.uniform(kc, (B,)) < frac_b,
                             lo_b + jax.random.randint(kb, (B,), 0, jnp.maximum(n_b, 1)),
                             lo_a + jax.random.randint(ka, (B,), 0, jnp.maximum(n_a, 1)))
        if lengths is not None:
            R = lengths[inst]
        start = jax.random.randint(k2, (B,), 0, R - T + 1)
        start = jnp.where(jax.random.uniform(k3, (B,)) < self.c["preroll_context_frac"], 0, start)
        ctx = start[:, None] + jnp.arange(T)[None]
        left = jnp.maximum(start - gap, 0)                      # rows [0, left) are allowed
        right0 = start + T + gap                                # rows [right0, R) are allowed
        n_allowed = left + jnp.maximum(R - right0, 0)
        u = jnp.floor(jax.random.uniform(k4, (B, Q)) * n_allowed[:, None]).astype(jnp.int32)
        qry = jnp.where(u < left[:, None], u, u - left[:, None] + right0[:, None])
        if self.c["query_mode"] == "context":
            qry = ctx
        return inst, ctx, qry

    def _loss(self, params, inv_scale, buf, key, n_valid, lengths=None, mix=None):
        R = buf["s"].shape[1]
        k_idx, k_eps = jax.random.split(key)
        inst, ctx, qry = self._sample_indices(k_idx, n_valid, R, lengths, mix)
        g = lambda name, idx: buf[name][inst[:, None], idx]
        mu, log_std = self._encode(params, g("s", ctx), g("a", ctx), g("sn", ctx), inv_scale)
        z = mu + jax.random.normal(k_eps, mu.shape) * jnp.exp(log_std)

        def mse(idx, zz):
            s, a, sn = g("s", idx), g("a", idx), g("sn", idx)
            _, tgt, mask = tokens_targets(s, a, sn, inv_scale)
            zz = jnp.broadcast_to(zz[:, None, :], (*s.shape[:2], zz.shape[-1]))
            pred = self.pred.apply({"params": params["pred"]}, s, a, zz)
            return jnp.mean(jnp.sum(mask * jnp.square(pred - tgt), -1))

        mse_q = mse(qry, z)
        kl = jnp.mean(0.5 * jnp.sum(jnp.square(mu) + jnp.exp(2 * log_std) - 1 - 2 * log_std, -1))
        loss = mse_q + self.c["kl_coef"] * kl
        info = dict(enc_loss=loss, enc_mse=mse_q, enc_kl=kl, enc_sigma=jnp.mean(jnp.exp(log_std)),
                    enc_log_sigma=jnp.mean(log_std), enc_mu_norm=jnp.mean(jnp.linalg.norm(mu, axis=-1)),
                    enc_mse_ctx=jax.lax.stop_gradient(mse(ctx, z)),
                    enc_mse_shuffled_h=jax.lax.stop_gradient(mse(qry, jnp.roll(z, 1, axis=0))))
        return loss, info

    def _train_scan(self, state, buf, key, n_valid, n_steps, lengths=None, mix=None):
        def body(st, k):
            (_, info), grads = jax.value_and_grad(self._loss, has_aux=True)(st.params, st.inv_scale, buf, k, n_valid,
                                                                            lengths, mix)
            upd, opt = self.tx.update(grads, st.opt_state, st.params)
            return st.replace(params=optax.apply_updates(st.params, upd), opt_state=opt, step=st.step + 1), info
        state, info = jax.lax.scan(body, state, jax.random.split(key, n_steps))
        return state, jax.tree_util.tree_map(jnp.mean, info)

    def _eval_mse(self, state, ctx_s, ctx_a, ctx_sn, q_s, q_a, q_sn, q_valid, shift=1):
        """Held-out prediction error of eval episodes: h = mu(pre-roll), queries = scored-episode transitions.
        Returns per-item mse with own h and with the h of the item ``shift`` places away (shuffled; use a shift
        that lands on a different parameter set)."""
        mu, _ = self._encode(state.params, ctx_s, ctx_a, ctx_sn, state.inv_scale)
        _, tgt, mask = tokens_targets(q_s, q_a, q_sn, state.inv_scale)
        mask = mask * q_valid[..., None]
        n = jnp.maximum(q_valid.sum(-1), 1.0)

        def per_item(z):
            zz = jnp.broadcast_to(z[:, None, :], (*q_s.shape[:2], z.shape[-1]))
            pred = self.pred.apply({"params": state.params["pred"]}, q_s, q_a, zz)
            return jnp.sum(mask * jnp.square(pred - tgt), (-1, -2)) / n
        return per_item(mu), per_item(jnp.roll(mu, shift, axis=0)), mu


def delta_inv_scale(s, sn, occ_mask_puck=True):
    """Per-dimension 1 / std of Delta over the given transitions (numpy, [N, 32], [N, 6])."""
    import numpy as np

    d = sn[:, [0, 1, 3, 4]] - s[:, [12, 13, 27, 28]]
    ok = np.ones_like(d, bool)
    if occ_mask_puck:
        good = (sn[:, 5] == 0) & (s[:, 29] == 0)
        ok[:, 2:] = good[:, None]
    std = np.array([d[ok[:, i], i].std() for i in range(4)])
    return 1.0 / np.maximum(std, 1e-4)
