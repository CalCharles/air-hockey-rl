"""Compare sparse and potential-based puck goal latents on frozen FB checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import torch

from scripts.fb.evaluate_puck_grid import grid_goals, post_contact_distances, true_puck_position
from scripts.fb.fb_training import Args, isolated_rng, make_env, policy_obs
from scripts.fb.models import load_policy


def sample_starts(env, seed):
    """Sample four starts in each cell of a 5x5 stratification of the spawn region."""
    rng = np.random.default_rng(seed)
    env.rng = np.random.RandomState(seed)
    margin = env.puck_radius + .01
    xs = np.linspace(env.table_x_top + margin,
                     env.table_x_top + env.puck_spawn_top_fraction * env.length, 6)
    ys = np.linspace(env.table_y_left + margin, env.table_y_right - margin, 6)
    starts = []
    for i in range(5):
        for j in range(5):
            for _ in range(4):
                position = [rng.uniform(xs[i], xs[i + 1]), rng.uniform(ys[j], ys[j + 1])]
                paddle, paddle_velocity = env.sample_paddle_spawn_in_workspace(margin=.01)
                speed = rng.uniform(env.puck_spawn_speed_min, env.puck_spawn_speed_max)
                angle = rng.uniform(0, 2 * np.pi)
                starts.append({
                    'seed': seed + len(starts), 'puck_position': position,
                    'puck_velocity': [speed * np.cos(angle), speed * np.sin(angle)],
                    'paddle_position': paddle, 'paddle_velocity': paddle_velocity,
                })
    return starts


def fit_latents(model, replay, goals, args, radius, sigma, seed):
    rng = np.random.default_rng(seed)
    count = len(replay['observation'])
    indices = rng.choice(count, min(args.inference_samples, count), replace=False)
    obs = replay['observation'][indices]
    next_obs = replay['next']['observation'][indices]
    visible = (obs[:, 29] < .5) & (next_obs[:, 29] < .5)
    current_distance = torch.cdist(obs[:, 27:29], torch.as_tensor(goals))
    next_distance = torch.cdist(next_obs[:, 27:29], torch.as_tensor(goals))
    sparse = (next_distance <= radius) & visible[:, None]
    potential = (args.discount * torch.exp(-.5 * (next_distance / sigma).square())
                 - torch.exp(-.5 * (current_distance / sigma).square())) * visible[:, None]
    # Inference is a linear reward-weighted sum of backward embeddings, followed
    # by projection. Share the expensive embedding pass across rewards and goals.
    rewards = torch.cat((replay['next']['reward'][indices], sparse, potential), dim=1)
    total = None
    for start in range(0, len(next_obs), model.cfg.inference_batch_size):
        end = start + model.cfg.inference_batch_size
        contribution = rewards[start:end].T @ model.backward_map(next_obs[start:end])
        total = contribution if total is None else total + contribution
    if not torch.isfinite(total).all() or (total.norm(dim=1) == 0).any():
        raise ValueError('Goal reward inference returned a non-finite or zero latent')
    latents = model.project_z(total)
    reference = model.reward_inference(next_obs, rewards[:, :1])
    torch.testing.assert_close(latents[:1], reference, atol=1e-5, rtol=1e-4)
    diagnostics = {
        'sample_count': len(indices), 'paired_visible': int(visible.sum()),
        'sparse_support': sparse.sum(dim=0).tolist(),
        'potential_positive': (potential > 0).sum(dim=0).tolist(),
        'potential_negative': (potential < 0).sum(dim=0).tolist(),
        'raw_latent_norms': total.norm(dim=1).tolist(),
    }
    return latents, diagnostics


def rollout(env, model, z, args, start, goals):
    env.get_puck_configuration = lambda: (start['puck_position'], start['puck_velocity'])
    env.get_paddle_configuration = lambda name: (start['paddle_position'], start['paddle_velocity'])
    with isolated_rng(start['seed']):
        obs, _ = env.reset(seed=start['seed'])
        np.testing.assert_allclose(true_puck_position(env), start['puck_position'], atol=1e-6)
        last_action = np.zeros(2, dtype=np.float32)
        positions, contacts = [], []
        while True:
            state = policy_obs(obs, last_action, args.use_last_action)
            last_action = model.act(torch.from_numpy(state[None]), z, mean=True).numpy()[0]
            obs, _, terminated, truncated, info = env.step(last_action)
            positions.append(true_puck_position(env))
            contacts.append(info.get('paddle_puck_collision_count', 0) > 0)
            if terminated or truncated:
                break
    return post_contact_distances(positions, contacts, goals), len(positions)


@torch.no_grad()
def evaluate(checkpoint, output, starts, goals, radius, sigma, seed):
    torch.set_num_threads(1)
    run = json.loads((checkpoint / 'run.json').read_text())
    args = replace(Args(**run['args']), device='cpu', wandb=False, tensorboard=False)
    env = make_env(run['sim_config'], args, seed)
    model = load_policy(checkpoint / 'policy', device='cpu').eval()
    replay = torch.load(checkpoint / 'continuation.pt', map_location='cpu', weights_only=True)['replay']
    latents, diagnostics = fit_latents(model, replay, goals, args, radius, sigma, seed)
    del replay
    count = len(goals)
    distances = np.full((3, count, len(starts)), np.inf)
    seed_label = f"full_s{run['args']['seed']}"
    methods = [('juggle', -1), *
               [(method, goal) for method in ('sparse', 'potential') for goal in range(count)]]
    try:
        with (output / f'{seed_label}_episodes.jsonl').open('w') as stream:
            for idx, (method, goal) in enumerate(methods):
                for start_idx, start in enumerate(starts):
                    d, length = rollout(env, model, latents[idx:idx + 1], args, start, goals)
                    if method == 'juggle':
                        distances[0, :, start_idx] = d
                    else:
                        distances[1 if method == 'sparse' else 2, goal, start_idx] = d[goal]
                    stream.write(json.dumps({
                        'method': method, 'goal': goal, 'start': start_idx, 'length': length,
                        'closest_distances_m': [float(v) if np.isfinite(v) else None for v in d],
                    }) + '\n')
                if idx % 5 == 0 or idx == len(methods) - 1:
                    stream.flush()
                    print(f'{seed_label}: {idx + 1}/{len(methods)} latent conditions', flush=True)
    finally:
        env.close()
    np.save(output / f'{seed_label}_distances.npy', distances)
    np.save(output / f'{seed_label}_latents.npy', latents.numpy())
    return {'seed': run['args']['seed'], 'step': run['step'], 'inference': diagnostics}, distances


def report(output, results, goals, radius):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 3, figsize=(11, 9), layout='constrained')
    for col, (metadata, distances) in enumerate(results):
        metadata['results'] = {}
        for row, name in enumerate(('juggle', 'sparse', 'potential')):
            values = distances[row]
            hits = (values <= radius).mean(axis=1)
            hits_10cm = (values <= .10).mean(axis=1)
            finite = values[np.isfinite(values)]
            metadata['results'][name] = {
                'success_5cm': float(hits.mean()), 'success_10cm': float(hits_10cm.mean()),
                'per_goal_5cm': hits.tolist(), 'per_goal_10cm': hits_10cm.tolist(),
                'contact_rate': float(np.isfinite(values).mean()),
                'median_closest_m_given_contact': float(np.median(finite)) if len(finite) else None,
            }
            ax = axes[row, col]
            heatmap = hits.reshape(5, 5)
            plot = ax.imshow(heatmap, vmin=0, vmax=1, cmap='viridis')
            for (i, j), rate in np.ndenumerate(heatmap):
                ax.text(j, i, f'{rate:.0%}', ha='center', va='center',
                        color='white' if rate < .55 else 'black')
            ax.set(title=f"Seed {metadata['seed']} · {name}", xticks=range(5), yticks=range(5),
                   xticklabels=[f'{v:.2f}' for v in goals[:5, 1]],
                   yticklabels=[f'{v:.2f}' for v in goals[::5, 0]],
                   xlabel='Across table (m)', ylabel='Along table (m)')
    fig.colorbar(plot, ax=axes, label='Post-contact hit rate within 5 cm')
    fig.savefig(output / 'success_heatmaps.png', dpi=160)
    (output / 'summary.json').write_text(json.dumps([metadata for metadata, _ in results], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoints', type=Path, nargs=3, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--seed', type=int, default=300_000)
    options = parser.parse_args()
    radius = sigma = .05
    configs = [json.loads((p / 'run.json').read_text()) for p in options.checkpoints]
    reference = configs[0]
    args = Args(**reference['args'])
    if (len({run['args']['seed'] for run in configs}) != len(configs)
            or any(run['sim_config'] != reference['sim_config']
                   or run['args']['action_latency_steps'] != args.action_latency_steps
                   or run['args']['backward_input'] != 'full' for run in configs)):
        raise ValueError('Expected distinct full-history seeds with the same environment')
    env = make_env(reference['sim_config'], args, options.seed)
    try:
        starts = sample_starts(env, options.seed)
        goals = grid_goals(env, 5, radius)
    finally:
        env.close()
    options.output.mkdir(parents=True, exist_ok=False)
    (options.output / 'design.json').write_text(json.dumps({
        'starts': starts, 'goals': goals.tolist(), 'radius_m': radius, 'sigma_m': sigma,
        'seed': options.seed, 'checkpoints': [str(p) for p in options.checkpoints],
    }, indent=2))
    with ProcessPoolExecutor(max_workers=options.workers) as pool:
        futures = [pool.submit(evaluate, path, options.output, starts, goals, radius, sigma, options.seed)
                   for path in options.checkpoints]
        results = [future.result() for future in futures]
    report(options.output, results, goals, radius)


if __name__ == '__main__':
    main()
