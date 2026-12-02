"""jg0 (scripts/goal_conditioned_rl/jg0.py, unchanged) with an optional context vector on the state-action side.

The observation the learner sees is ``[s (base_obs_dim) | ctx (ctx_dim)]``. ctx is the dynamics context h (or, in
the oracle arm, the true normalized DR parameters). It passes through ``stop_gradient`` and goes to

    * the critic's state-action encoder phi(s, a, ctx)   if ctx_critic
    * the actor pi(a | s, ctx, g)                        if ctx_actor

never to the goal encoder psi(g). With ctx_dim = 0 and matmul_precision 'highest' the math is exactly jg0's
(tested in test_context_encoder.py). ``matmul_precision`` is jg0's hard-coded 'highest' by default; 'high' is
an opt-in speed knob (applies to every arm alike).

Everything else (ensemble heads, lane rule, energy, entropy tuning, jitter, NaN guard) is jg0's code: CtxHead only
overrides how observations are split between the critic and the actor.
"""

from __future__ import annotations

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from scripts.goal_conditioned_rl import jg0

CTX_FIELDS = ("base_obs_dim", "ctx_dim", "ctx_critic", "ctx_actor", "matmul_precision")


class CtxHead(jg0._Head):
    def views(self, obs):
        c = self.config
        d = c["base_obs_dim"]
        base = obs[..., :d]
        ctx = jax.lax.stop_gradient(obs[..., d:])
        critic = jnp.concatenate([base, ctx], -1) if c["ctx_critic"] else base
        actor = jnp.concatenate([base, ctx], -1) if c["ctx_actor"] else base
        return critic, actor

    def score(self, params, obs, actions, goals, paired=False):
        critic_obs, _ = self.views(obs)
        return super().score(params, critic_obs, actions, goals, paired)

    def loss(self, params, batch, key):  # = jg0._Head.loss with the actor reading its own view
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
            dist = self.apply('actor', actor_obs, goals, params=params)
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

    def act(self, obs, goals, seed=None, temperature=1.):
        _, actor_obs = self.views(obs)
        dist = self.apply('actor', actor_obs, goals, temperature=temperature)
        return jnp.clip(dist.mode() if seed is None else dist.sample(seed=seed), -1, 1)


class CtxLearner(jg0.Learner):
    @classmethod
    def create(cls, seed, example_batch, config=None):  # = jg0.Learner.create with CtxHead and per-view inits
        c = dict(config)
        for k in CTX_FIELDS:
            assert k in c, f"CtxLearner config needs {k}"
        jg0._validate_config(c)
        obs, actions, goals = (jnp.asarray(example_batch[k]) for k in ('observations', 'actions', 'value_goals'))
        assert obs.shape[-1] == c["base_obs_dim"] + c["ctx_dim"], (obs.shape, c["base_obs_dim"], c["ctx_dim"])
        c.update(observation_dim=obs.shape[-1], action_dim=actions.shape[-1], goal_dim=goals.shape[-1])
        if c['target_entropy'] is None:
            c['target_entropy'] = -c['entropy_param'] * actions.shape[-1]
        c = flax.core.FrozenDict(c)
        model = jg0.ModuleDict(dict(sa_encoder=jg0.ScalingCRLEncoder(c, c['phi_transform'] == 'residual'),
            g_encoder=jg0.ScalingCRLEncoder(c), actor=jg0.ScalingCRLActor(c, actions.shape[-1]),
            alpha=jg0.LogParam()))
        probe = CtxHead(None, None, None, None, None, model, c)
        critic_obs, actor_obs = probe.views(obs)
        arguments = dict(sa_encoder=(critic_obs, actions), g_encoder=(goals,), actor=(actor_obs, goals), alpha=())
        heads = []
        for i in range(c['ensemble_heads']):
            head_seed = seed if i == 0 else int(np.random.SeedSequence([seed, 421, i]).generate_state(1)[0])
            prior_seed = int(np.random.SeedSequence([seed, 997, i]).generate_state(1)[0])
            rng, init_key = jax.random.split(jax.random.PRNGKey(head_seed))
            params = model.init(init_key, **arguments)['params']
            prior_key = jax.random.split(jax.random.PRNGKey(prior_seed))[1]
            prior = model.init(prior_key, **arguments)['params']
            prior = {k: prior[k] for k in ('modules_sa_encoder', 'modules_g_encoder')}
            heads.append(CtxHead(params, prior, optax.adam(c['lr']).init(params), rng,
                                 jnp.asarray(1, jnp.int32), model, c))
        agent = cls(jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *heads), jnp.asarray(0, jnp.int32))
        agent.validate_batch(example_batch)
        return agent


def make_config(jg0_overrides: dict, ctx_dim: int, ctx_critic: bool, ctx_actor: bool,
                matmul_precision: str = "highest", base_obs_dim: int = 32) -> dict:
    c = dict(jg0.get_config("best", **(jg0_overrides or {})))
    c.update(base_obs_dim=int(base_obs_dim), ctx_dim=int(ctx_dim), ctx_critic=bool(ctx_critic and ctx_dim > 0),
             ctx_actor=bool(ctx_actor and ctx_dim > 0), matmul_precision=str(matmul_precision))
    return c


def build(seed: int, cfg: dict):
    d = cfg["base_obs_dim"] + cfg["ctx_dim"]
    example = dict(observations=jnp.zeros((2, d)), actions=jnp.zeros((2, 2)), value_goals=jnp.zeros((2, 4)),
                   actor_goals=jnp.zeros((2, 4)))
    with jax.default_device(jax.devices("cpu")[0]):
        return CtxLearner.create(int(seed), example, cfg)
