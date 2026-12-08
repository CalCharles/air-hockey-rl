"""Batched episode rollouts of an agent in Box2D envs, recorded as an EpisodeStore."""

from __future__ import annotations

import numpy as np

from scripts.simdist.common import episode_config, juggle_stats, make_env, mean_se
from scripts.simdist.data import EpisodeStore


def run_episodes(agent, base_cfg: dict, seeds, horizon: int, store: EpisodeStore | None = None) -> list[dict]:
    """Run one episode per seed in parallel (each up to `horizon` steps); episodes that reach
    the horizon are recorded as truncated, failures as terminated."""
    envs, obs = [], []
    for s in seeds:
        env, o = make_env(episode_config(base_cfg, seed=int(s), max_timesteps=horizon + 1), int(s))
        envs.append(env)
        obs.append(o)
    n = len(envs)
    O = [[o] for o in obs]
    A, R = [[] for _ in range(n)], [[] for _ in range(n)]
    contacts, done, terminated, reasons = np.zeros(n, int), np.zeros(n, bool), np.zeros(n, bool), [None] * n
    active = np.arange(n)
    agent.reset(np.stack(obs))
    cur = np.stack(obs)
    try:
        for _ in range(horizon):
            actions = np.clip(agent.act(cur), -1, 1).astype(np.float32)
            nxt = np.empty_like(cur)
            keep = np.ones(len(active), bool)
            for j, i in enumerate(active):
                o, r, term, trunc, info = envs[i].step(actions[j])
                o = np.asarray(o, np.float32)
                nxt[j] = o
                O[i].append(o)
                A[i].append(actions[j])
                R[i].append(float(np.asarray(r).reshape(-1)[0]))
                contacts[i] += int(info.get("paddle_puck_collision_count", 0))
                if term or trunc:
                    keep[j], done[i], terminated[i] = False, True, bool(term)
                    reasons[i] = info.get("episode_end_reasons")
            agent.observe(actions, nxt)
            if not keep.all():
                agent.select(keep)
                active, nxt = active[keep], nxt[keep]
            if len(active) == 0:
                break
            cur = nxt
    finally:
        for env in envs:
            env.close()
    rows = []
    for i, s in enumerate(seeds):
        if store is not None:
            store.add(np.asarray(O[i]), np.asarray(A[i]), np.asarray(R[i]), bool(terminated[i]))
        rows.append({"seed": int(s), "steps": len(A[i]), "return": float(np.sum(R[i])),
                     "terminated": bool(terminated[i]), "reached_horizon": len(A[i]) == horizon and not done[i],
                     "contacts": int(contacts[i]), "juggles": juggle_stats(np.asarray(O[i][1:]))[1],
                     "end_reasons": reasons[i]})
    return rows


def summarize(rows: list[dict]) -> dict:
    out = {"episodes": len(rows)}
    for key in ("steps", "juggles", "contacts", "return"):
        out[key] = mean_se([r[key] for r in rows])
    out["reached_horizon"] = mean_se([float(r["reached_horizon"]) for r in rows])
    return out


def format_summary(name: str, s: dict) -> str:
    f = lambda k: f"{s[k][0]:.1f} ± {s[k][1]:.1f}"
    return (f"{name}: steps {f('steps')} | juggles {f('juggles')} | contacts {f('contacts')} | "
            f"reached horizon {s['reached_horizon'][0]:.0%} ± {s['reached_horizon'][1]:.0%} (n={s['episodes']}, ± SE)")
