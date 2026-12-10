"""Residual-actor adaptation for the jg0_ctx CRL learners (spec 11.3).

The pretrained actor is frozen as the *base*. A residual network (jg0's actor trunk: same ResidualMLP width / depth,
same inputs, i.e. the actor's view of the observation (+ ctx in the h -> actor arm) and the goal) outputs ``r``; the
policy is the base's tanh-Gaussian with its pre-tanh mean shifted:

    loc = base_loc(s, g) + residual_scale * tanh(r(s, g)),     scale = base_scale(s, g)

The residual's output layer is zero-initialised, so at step 0 the policy is exactly the pretrained policy (the
11.2 "source" and "target before" numbers apply unchanged). Shifting the pre-tanh mean keeps the actor's
sample_and_log_prob (entropy term, alpha dual) exact. This mirrors the TD3 residual recipe
(``scripts/td3/residual_agent.py``: frozen base, zero-init residual head, residual_scale 0.15).

What trains:
  * residual actor: its own Adam (fresh state), jg0's lr;
  * critic (phi / psi) and alpha: the head's Adam, as in 11.2;
      critic="existing"  pretrained weights + checkpoint Adam state (11.3b);
      critic="fresh"     phi / psi re-initialised and a fresh Adam state for the whole head (11.3a, TD3-style);
  * base actor: frozen (its parameters are restored after every Adam step, so Adam momentum cannot move it).
"""

from __future__ import annotations

from typing import Any

import distrax
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
import optax

from scripts.goal_conditioned_rl import jg0, jg0_ctx

CRITIC_KEYS = ("modules_sa_encoder", "modules_g_encoder")
ACTOR_KEY = "modules_actor"


class ResidualActorNet(nn.Module):
    """jg0.ScalingCRLActor's trunk + a zero-initialised mean-shift layer (no std head: the base's std is used)."""
    config: Any
    action_dim: int

    @nn.compact
    def __call__(self, observations, goals):
        c = self.config
        h = jg0.ResidualMLP(c['network_width'], c['network_depth'], None, c['layer_norm'], c['use_relu'])(
            jnp.concatenate([observations, goals], -1))
        return nn.Dense(self.action_dim, kernel_init=nn.initializers.zeros, bias_init=nn.initializers.zeros,
                        name='residual_out')(h)


class ResidualCtxHead(jg0_ctx.CtxHead):
    res_params: Any
    res_opt_state: Any
    res_model: Any = flax.struct.field(pytree_node=False)
    res_scale: float = flax.struct.field(pytree_node=False)

    def policy(self, params, res_params, actor_obs, goals, temperature=1.):
        base = self.apply('actor', actor_obs, goals, temperature=temperature,
                          params=jax.lax.stop_gradient(params))
        normal = base.distribution
        r = self.res_model.apply({'params': res_params}, actor_obs, goals)
        loc = normal.loc + self.res_scale * jnp.tanh(r)
        return jg0.TransformedWithMode(distrax.MultivariateNormalDiag(loc=loc, scale_diag=normal.scale_diag),
                                       distrax.Block(distrax.Tanh(), ndims=1))

    def loss(self, params, res_params, batch, key):  # = CtxHead.loss with the residual policy
        with jax.default_matmul_precision(self.config["matmul_precision"]):
            c = self.config
            critic_key, actor_key = jax.random.split(key)
            obs, actions, goals = batch['observations'], batch['actions'], batch['value_goals']
            if c['critic_goal_jitter']:
                goals = goals + c['critic_goal_jitter'] * jax.random.normal(
                    jax.random.fold_in(critic_key, 2), goals.shape)
            logits = self.score(params, obs, actions, goals)
            lse = jax.nn.logsumexp(logits, axis=1)
            weights = batch.get('weights', jnp.ones(len(obs)))
            nce = lse - jnp.diagonal(logits)
            penalty = jnp.square(jax.nn.logsumexp(logits + 1e-6, axis=1))
            critic = jnp.mean(weights * nce) + c['logsumexp_penalty_coef'] * jnp.mean(weights * penalty)
            goals = batch['actor_goals']
            _, actor_obs = self.views(obs)
            dist = self.policy(params, res_params, actor_obs, goals)
            actions, logp = dist.sample_and_log_prob(seed=actor_key)
            score = self.score(self.params, obs, actions, goals, paired=True)
            alpha = self.apply('alpha') if c['fixed_alpha'] is None else jnp.asarray(c['fixed_alpha'])
            objective = -score if c['disable_entropy'] else jax.lax.stop_gradient(alpha) * logp - score
            actor = jnp.mean(weights * objective)
            entropy = -jax.lax.stop_gradient(weights * logp).mean()
            dual = 0. if c['fixed_alpha'] is not None else self.apply('alpha', params=params) * (
                entropy - c['target_entropy'])
            return critic + actor + dual, dict(critic_loss=critic, actor_loss=actor,
                entropy=entropy, alpha=alpha, q=score.mean(), logsumexp=lse.mean())

    def update(self, batch):
        rng, key = jax.random.split(self.rng)
        (_, info), (grads, res_grads) = jax.value_and_grad(self.loss, argnums=(0, 1), has_aux=True)(
            self.params, self.res_params, batch, key)
        updates, opt_state = optax.adam(self.config['lr']).update(grads, self.opt_state, self.params)
        params = optax.apply_updates(self.params, updates)
        params = jax.tree_util.tree_map_with_path(  # base actor frozen: undo Adam's momentum step on it
            lambda path, new, old: old if _top_key(path) == ACTOR_KEY else new, params, self.params)
        res_updates, res_opt_state = optax.adam(self.config['lr']).update(res_grads, self.res_opt_state,
                                                                          self.res_params)
        info = dict(info, residual_abs=jnp.mean(jnp.abs(self.res_scale * jnp.tanh(
            self.res_model.apply({'params': self.res_params}, self.views(batch['observations'])[1],
                                 batch['actor_goals'])))))
        return self.replace(params=params, opt_state=opt_state, rng=rng, step=self.step + 1,
                            res_params=optax.apply_updates(self.res_params, res_updates),
                            res_opt_state=res_opt_state), info

    def act(self, obs, goals, seed=None, temperature=1.):
        _, actor_obs = self.views(obs)
        dist = self.policy(self.params, self.res_params, actor_obs, goals, temperature)
        return jnp.clip(dist.mode() if seed is None else dist.sample(seed=seed), -1, 1)


def _top_key(path):
    k = path[0]
    return getattr(k, 'key', getattr(k, 'name', None))


def _replace_keys(tree, new, keys):
    """tree with its top-level ``keys`` taken from ``new`` (dict / FrozenDict preserved)."""
    out = {k: (new[k] if k in keys else v) for k, v in tree.items()}
    return flax.core.FrozenDict(out) if isinstance(tree, flax.core.FrozenDict) else out


def make_residual(learner: jg0_ctx.CtxLearner, residual_scale: float, critic: str, seed: int):
    """Wrap a loaded CtxLearner: frozen base actor + zero-init residual; critic 'existing' or 'fresh'."""
    assert critic in ("existing", "fresh"), critic
    heads = learner.heads
    c = heads.config
    E = int(c['ensemble_heads'])
    obs = jnp.zeros((2, c['observation_dim']), jnp.float32)
    goals = jnp.zeros((2, c['goal_dim']), jnp.float32)
    probe = jg0_ctx.CtxHead(None, None, None, None, None, heads.model, c)
    _, actor_obs = probe.views(obs)
    res_model = ResidualActorNet(c, int(c['action_dim']))
    keys = jax.random.split(jax.random.PRNGKey(int(np.random.SeedSequence([seed, 3113]).generate_state(1)[0])), E)
    res_params = jax.vmap(lambda k: res_model.init(k, actor_obs, goals)['params'])(keys)
    res_opt_state = jax.vmap(optax.adam(c['lr']).init)(res_params)
    params, opt_state = heads.params, heads.opt_state
    if critic == "fresh":
        fresh_seed = int(np.random.SeedSequence([seed, 7717]).generate_state(1)[0])
        fresh = jax.device_put(jg0_ctx.build(fresh_seed, dict(c)).heads.params, jax.devices()[0])
        params = _replace_keys(params, fresh, CRITIC_KEYS)
        opt_state = jax.vmap(optax.adam(c['lr']).init)(params)
    rh = ResidualCtxHead(params, heads.prior_params, opt_state, heads.rng, heads.step, heads.model, c,
                         res_params, res_opt_state, res_model, float(residual_scale))
    return learner.replace(heads=rh)
