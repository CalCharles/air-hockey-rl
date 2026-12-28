"""Per-target TD3 with frozen CRL routing and trainable actor mean layers."""
import json
import sys
from pathlib import Path

import flax.linen as nn
from flax import serialization
import jax
import jax.numpy as j
import numpy as np
import optax

from .crl_env import load_sim_config, make_env, policy_state
from .jg0 import ResidualMLP
from .jg0_ctx import CtxLearner
from .s2_juggle import choose
from .train_jg0 import lattice_goals


class Twins(nn.Module):
    @nn.compact
    def __call__(self, s, a):
        values = []
        for _ in range(2):
            x = j.concatenate([s, a], -1)
            for _ in range(2):
                x = nn.relu(nn.Dense(256)(x))
            values.append(nn.Dense(1)(x))
        return j.concatenate(values, -1)


def act(p, features, ids):
    logits = j.einsum('bi,bij->bj', features, p['kernel'][ids]) + p['bias'][ids]
    return j.tanh(logits)


@jax.jit
def encode(policy, states, goals):
    c = policy.config
    candidates = policy.candidates(states, goals)
    scores = policy.candidate_scores(states, goals, candidates).mean(0)
    ids = scores.argmax(0)
    net = ResidualMLP(c['network_width'], c['network_depth'], None,
                      c['layer_norm'], c['use_relu'])
    x = j.concatenate([states, goals], -1)
    features = jax.vmap(lambda p: net.apply({'params': p}, x))(
        policy.heads.params['modules_actor']['ResidualMLP_0'])
    return features[ids, j.arange(len(x))], ids


def train(root, target, method, seed, smoke=False):
    assert jax.default_backend() == 'gpu'
    out = root / ('smoke' if smoke else 'ft28') / f'{target}_{method}_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    policy = jax.device_put(CtxLearner.load(root / 'final_policy.msgpack'))
    original = policy.heads.params['modules_actor']['Dense_0']
    assert policy.config['ensemble_eval_head'] == -1
    goals = lattice_goals()
    data = json.loads(Path('configs/crl/sim2sim/targets.json').read_text())
    setting = data['settings']['s2']
    sim = data['sims'][setting['sim']]
    cfg = load_sim_config(max_timesteps=250)
    cfg['simulator_params'].update(sim['sim_overrides'])
    cfg['simulator_params'].update(setting['targets'][target])
    n = 10
    envs = [make_env(cfg, 42, sim['action_latency']) for _ in range(n)]
    rng = np.random.default_rng(3000 + seed)
    goal_rng = np.random.default_rng(5000 + seed)
    key = jax.random.PRNGKey(seed)
    center = np.repeat(goals[17:18], n, axis=0)
    aopt = optax.adam(1e-5)
    qopt = optax.adam(3e-4)
    model = Twins()
    critic = model.init(key, j.zeros((n,32)), j.zeros((n,2)))
    state = original, critic, original, critic, aopt.init(original), qopt.init(critic)

    @jax.jit
    def update(state, batch, key, improve):
        actor, q, ta, tq, ao, qo = state
        s, a, r, sn, done, h, i, hn, ix = batch
        noise = j.clip(.1 * jax.random.normal(key, a.shape), -.2, .2)
        an = j.clip(act(ta, hn, ix) + noise, -1, 1)
        y = r + .99 * (1-done) * model.apply(tq, sn, an).min(-1)
        def qloss(p):
            return j.mean((model.apply(p, s, a) - y[:,None])**2)
        loss, grad = jax.value_and_grad(qloss)(q)
        dq, qo = qopt.update(grad, qo)
        q = optax.apply_updates(q, dq)
        def step(args):
            p, opt = args
            def objective(w):
                a = act(w, h, i)
                anchor = act(original, h, i)
                return -model.apply(q, s, a)[:,0].mean() + 10*j.mean((a-anchor)**2)
            dp, opt = aopt.update(jax.grad(objective)(p), opt)
            return optax.apply_updates(p, dp), opt
        actor, ao = jax.lax.cond(improve, step, lambda x: x, (actor, ao))
        return (actor, q, optax.incremental_update(actor, ta, .005),
                optax.incremental_update(q, tq, .005), ao, qo), loss

    infer = jax.jit(act)
    def reset(k, sd):
        return policy_state(envs[k].reset(seed=int(sd))[0], np.zeros(2))

    def evaluate(actor, check=False):
        x = np.stack([reset(k, 8000000 + seed*n + k) for k in range(n)])
        returns = np.zeros(n)
        lengths = np.zeros(n, int)
        alive = np.ones(n, bool)
        for t in range(10 if smoke else 250):
            actions = np.array(infer(actor, *encode(policy, x, center)))
            if check and t == 0:
                np.testing.assert_allclose(actions, policy.sample_actions(x, center), atol=2e-5)
            for k in np.flatnonzero(alive):
                o,r,d,tr,_ = envs[k].step(actions[k])
                x[k] = policy_state(o, actions[k])
                returns[k] += r
                lengths[k] += 1
                alive[k] = not (d or tr)
            if not alive.any():
                break
        return returns.tolist(), lengths.tolist()

    before = evaluate(original, True)
    print('before', before)
    warm, total, preupdates = (100, 300, 10) if smoke else (10000,34000,2000)
    counts, sums = np.zeros(35), np.zeros(35)
    replay = {}
    cursor = 0
    updates = 0
    def learn(state, num, online):
        nonlocal updates
        for _ in range(num):
            idx = rng.integers(cursor, size=256)
            batch = tuple(replay[name][idx] for name in ('s','a','r','sn','done','h','i','hn','ix'))
            state, loss = update(state, batch, jax.random.fold_in(key, updates),
                                 online and updates % 2 == 1)
            updates += 1
        assert np.isfinite(float(loss))
        return state, float(loss)

    for online, budget in [(False,warm),(True,total-warm)]:
        x = np.zeros((n,32), np.float32)
        active = np.zeros(n, bool)
        g = np.zeros(n, int)
        returns = np.zeros(n)
        lengths = np.zeros(n, int)
        pending = list(goal_rng.permutation(35))
        for t in range(budget//n):
            for k in np.flatnonzero(~active):
                x[k] = reset(k, rng.integers(1,2**31))
                if online:
                    g[k] = 17
                elif method == 'weighted' and pending:
                    g[k] = pending.pop()
                else:
                    g[k] = choose(method, goal_rng, counts, sums)
                active[k], lengths[k], returns[k] = True, 0, 0
            h,i = encode(policy, x, center)
            if online:
                a = np.array(infer(state[0], h, i))
                a = np.clip(a + rng.normal(0,.05,a.shape),-1,1).astype(np.float32)
            else:
                a = np.array(policy.sample_actions(x, goals[g]))
            sn = np.empty_like(x)
            r,done = np.zeros(n,np.float32),np.zeros(n,np.float32)
            for k,e in enumerate(envs):
                o,r[k],term,tr,_ = e.step(a[k])
                sn[k] = policy_state(o,a[k])
                lengths[k] += 1
                returns[k] += r[k]
                done[k] = term
                if term or tr or lengths[k] >= 250:
                    active[k] = False
                    if not online:
                        counts[g[k]] += 1
                        sums[g[k]] += returns[k]
            hn,ix = encode(policy,sn,center)
            for name,v in dict(s=x,a=a,r=r,sn=sn,done=done,h=h,i=i,hn=hn,ix=ix,goal=g,
                               end=~active | (t+1 == budget//n)).items():
                if name not in replay:
                    replay[name] = np.empty((total,*v.shape[1:]),v.dtype)
                replay[name][cursor:cursor+n] = v
            cursor += n
            x = sn
            if online:
                state, loss = learn(state, 2, True)
                if cursor % 2000 == 0:
                    print(cursor, 'critic mse', loss, 'reward/step', replay['r'][cursor-2000:cursor].mean())
        if not online:
            state, loss = learn(state, preupdates, False)
            print('critic warmup', loss, 'collection', replay['r'][:cursor].mean())
            (out/'warm_critic.msgpack').write_bytes(serialization.to_bytes(state[1]))
    delta = float(j.linalg.norm(state[0]['kernel'] - original['kernel']))
    assert delta > 0 and np.isfinite(delta)
    path = out/'actor.msgpack'
    path.write_bytes(serialization.to_bytes(state[0]))
    after = evaluate(serialization.from_bytes(original,path.read_bytes()))
    print('after', after, 'actor change', delta)
    (out/'critic.msgpack').write_bytes(serialization.to_bytes(state[1]))
    np.savez(out/'replay.npz', **{k:v for k,v in replay.items() if k not in ('h','hn','ix','i')})
    result = dict(before=before,after=after,delta=delta,updates=updates,
                  transitions=cursor+sum(before[1])+sum(after[1]),target=target,method=method,seed=seed)
    assert result['transitions'] < 40000
    (out/'result.json').write_text(json.dumps(result))
    print(json.dumps(result))


if __name__ == '__main__':
    train(Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), '--smoke' in sys.argv)


def load_actor(source_checkpoint, actor_checkpoint):
    """Return deterministic juggling actions for batched 32-D policy_state inputs."""
    policy = jax.device_put(CtxLearner.load(source_checkpoint))
    initial = policy.heads.params['modules_actor']['Dense_0']
    params = serialization.from_bytes(initial, Path(actor_checkpoint).read_bytes())
    infer = jax.jit(act)
    center = lattice_goals()[17]

    def actions(states):
        commands = np.repeat(center[None], len(states), axis=0)
        return np.asarray(infer(params, *encode(policy, states, commands)))

    return actions
