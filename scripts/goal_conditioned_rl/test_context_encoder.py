"""Unit tests for the context encoder and the context-conditioned jg0 learner.

    .venv/bin/python -m scripts.goal_conditioned_rl.test_context_encoder      (no pytest needed)
    pytest scripts/goal_conditioned_rl/test_context_encoder.py -q              (where pytest is installed)
"""

from __future__ import annotations

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

# exact-equality tests: on GPU the default (TF32-like) matmuls make a token permutation change the summation order by
# ~1e-4; full precision keeps them deterministic to float32 round-off
jax.config.update("jax_default_matmul_precision", "highest")

try:
    import pytest
    parametrize = pytest.mark.parametrize
except ImportError:  # plain runner below
    def parametrize(name, values):
        def deco(f):
            f._params = (name, values)
            return f
        return deco

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.goal_conditioned_rl import jg0, jg0_ctx  # noqa: E402
from scripts.goal_conditioned_rl.context_encoder import ContextModel  # noqa: E402

SMALL = dict(network_width=32, network_depth=4, repr_dim=8, ensemble_collection_lanes=8)


def _model(**kw):
    return ContextModel(dict(dict(context_len=20, n_queries=8, query_gap=5, latent_dim=12, batch_size=4, pred_hidden=(32,)), **kw))


def _context(key, n, T):
    k1, k2, k3 = jax.random.split(key, 3)
    s = jax.random.normal(k1, (n, T, 32))
    a = jax.random.uniform(k2, (n, T, 2), minval=-1, maxval=1)
    sn = jax.random.normal(k3, (n, T, 6)).at[..., 2].set(0.0).at[..., 5].set(0.0)
    return s, a, sn


def test_shuffle_invariance():
    m = _model()
    st = m.init(0, inv_scale=np.array([3.0, 2.0, 1.5, 1.0]))
    s, a, sn = _context(jax.random.PRNGKey(1), 3, m.T)
    mu, ls = m.mu_logstd(st, s, a, sn)
    for seed in range(3):
        perm = np.random.default_rng(seed).permutation(m.T)
        mu2, ls2 = m.mu_logstd(st, s[:, perm], a[:, perm], sn[:, perm])
        np.testing.assert_allclose(np.asarray(mu), np.asarray(mu2), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(ls), np.asarray(ls2), rtol=1e-5, atol=1e-5)
    # and the output does depend on the content (not trivially constant)
    mu3, _ = m.mu_logstd(st, s[::-1], a[::-1], sn[::-1])
    assert not np.allclose(np.asarray(mu), np.asarray(mu3))


def test_encoder_trains():
    m = _model(batch_size=16, lr=1e-3)
    st = m.init(0)
    key = jax.random.PRNGKey(0)
    s, a, sn = _context(key, 6, 60)
    buf = dict(s=s, a=a, sn=sn)
    st, info0 = m.train_scan(st, buf, key, jnp.int32(6), n_steps=5)
    st, info1 = m.train_scan(st, buf, jax.random.PRNGKey(1), jnp.int32(6), n_steps=100)
    assert float(info1["enc_mse"]) < float(info0["enc_mse"])
    assert np.isfinite(float(info1["enc_kl"]))


@parametrize("ctx_actor", [False, True])
def test_no_gradient_from_crl_into_encoder(ctx_actor):
    """The CRL loss (critic + actor + alpha) gives exactly zero gradient on the encoder parameters, with h fed
    through the critic (and the actor)."""
    m = _model()
    st = m.init(0)
    cfg = jg0_ctx.make_config(SMALL, ctx_dim=m.c["latent_dim"], ctx_critic=True, ctx_actor=ctx_actor)
    learner = jg0_ctx.build(0, cfg)
    head = jax.tree_util.tree_map(lambda x: x[0], learner.heads)
    B = 6
    s, a, sn = _context(jax.random.PRNGKey(2), B, m.T)
    obs = jax.random.normal(jax.random.PRNGKey(3), (B, 32))
    batch = dict(actions=jnp.zeros((B, 2)), value_goals=jax.random.normal(jax.random.PRNGKey(4), (B, 4)))
    batch["actor_goals"] = batch["value_goals"]

    def crl_loss(enc_params, which):
        mu, _ = m._encode(enc_params, s, a, sn, st.inv_scale)
        b = dict(batch, observations=jnp.concatenate([obs, mu], -1))
        total, info = head.loss(head.params, b, jax.random.PRNGKey(5))
        return {"total": total, "critic": info["critic_loss"], "actor": info["actor_loss"]}[which]

    for which in ("total", "critic", "actor"):
        g = jax.grad(crl_loss)(st.params, which)
        leaves = jax.tree_util.tree_leaves(g)
        assert leaves and all(float(jnp.max(jnp.abs(x))) == 0.0 for x in leaves), which

    # sanity: without the stop-gradient the same path would carry gradient (the test can fail)
    def leaky(enc_params):
        mu, _ = m._encode(enc_params, s, a, sn, st.inv_scale)
        crit_obs = jnp.concatenate([obs, mu], -1)
        phi = head.apply('sa_encoder', crit_obs, batch["actions"])
        return jnp.sum(phi)
    g = jax.grad(leaky)(st.params)
    assert any(float(jnp.max(jnp.abs(x))) > 0 for x in jax.tree_util.tree_leaves(g))


def test_ctx_uses_right_views():
    cfg = jg0_ctx.make_config(SMALL, ctx_dim=5, ctx_critic=True, ctx_actor=False)
    learner = jg0_ctx.build(0, cfg)
    p = learner.heads.params
    critic_in = p["modules_sa_encoder"]["ResidualMLP_0"]["Dense_0"]["kernel"].shape[-2]
    actor_in = p["modules_actor"]["ResidualMLP_0"]["Dense_0"]["kernel"].shape[-2]
    goal_in = p["modules_g_encoder"]["ResidualMLP_0"]["Dense_0"]["kernel"].shape[-2]
    assert (critic_in, actor_in, goal_in) == (32 + 5 + 2, 32 + 4, 4)
    cfg = jg0_ctx.make_config(SMALL, ctx_dim=5, ctx_critic=True, ctx_actor=True)
    p = jg0_ctx.build(0, cfg).heads.params
    assert p["modules_actor"]["ResidualMLP_0"]["Dense_0"]["kernel"].shape[-2] == 32 + 5 + 4


def test_ctx_dim0_equals_jg0():
    """Baseline arm: CtxLearner with no context is jg0, update for update."""
    cfg = jg0_ctx.make_config(SMALL, ctx_dim=0, ctx_critic=False, ctx_actor=False)
    ours = jg0_ctx.build(0, cfg)
    ref_cfg = jg0.get_config("best", **SMALL)
    example = dict(observations=jnp.zeros((2, 32)), actions=jnp.zeros((2, 2)), value_goals=jnp.zeros((2, 4)),
                   actor_goals=jnp.zeros((2, 4)))
    ref = jg0.Learner.create(0, example, ref_cfg)
    rng = np.random.default_rng(0)
    for _ in range(3):
        g = jnp.asarray(rng.normal(size=(16, 4)), jnp.float32)
        b = dict(observations=jnp.asarray(rng.normal(size=(16, 32)), jnp.float32),
                 actions=jnp.asarray(rng.uniform(-1, 1, (16, 2)), jnp.float32), value_goals=g, actor_goals=g)
        ours, i1 = ours.update(b)
        ref, i2 = ref.update(b)
        assert abs(float(i1["critic_loss"]) - float(i2["critic_loss"])) < 1e-6
    for x, y in zip(jax.tree_util.tree_leaves(ours.heads.params), jax.tree_util.tree_leaves(ref.heads.params)):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            for v in (fn._params[1] if hasattr(fn, "_params") else [None]):
                fn(v) if v is not None else fn()
                print("PASS", name, "" if v is None else v, flush=True)
