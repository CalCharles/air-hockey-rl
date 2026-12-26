# Sparse and Gaussian potential rewards for frozen FB puck aiming

## Evaluation design

The three full-history policies came from the paused from-scratch campaign [E067](../experiment_logbook.md#e067). The checkpoints were full seed 0 at 29.25M steps, seed 1 at 29.50M and seed 2 at 27.75M. Each used its saved nominal real-plant simulator, including two steps of action latency.

- **Targets.** A 5×5 grid of puck-center destinations in the upper half. Points were inset from the edges by the puck radius plus 5 cm.
- **Starts.** Four random puck positions in each of 25 strata spanning the usual puck spawn region, for 100 starts. Each has a fixed random puck speed and heading and a fixed paddle spawn with zero paddle velocity. The 100 full states, their reset seeds and the goal coordinates are saved in `design.json`.
- **Inference.** Draw 300,000 transitions without replacement from each checkpoint's saved replay. Use the same rows for both goal rewards at all targets. Set goal weights to zero when the puck is occluded in either observation. Distances use the most recent observed puck position in each history. Reward-weighted next-state backward embeddings are summed and projected to obtain one latent per reward and target. The fixed juggling latent uses the replay's original juggling rewards.
- **Sparse reward.** Zero or one depending on whether the next observed puck position lies within 5 cm of the target. Each goal has its own inferred latent.
- **Gaussian transition reward.** The reward is `0.975 × Φ(next) − Φ(current)`, with `Φ = exp(−distance² / (2 × 0.05²))` and distance in meters. This is used on its own, with the observed terminal state retained in the formula.
- **Rollouts.** Each frozen policy uses deterministic mean actions and a fixed latent through each episode. Each of the 25 targets gets 100 starts for each of the two reward definitions. Score the true end-of-step puck center after first paddle contact. The target does not terminate the episode. The single set of 100 juggling rollouts per checkpoint is scored against all 25 goals. This gives 15,300 physical rollouts and 22,500 target-level outcomes.
- **Scoring.** Compare hit rates at 5 cm and 10 cm and retain distances to all targets for each rollout. Uncontacted episodes count as misses. For paired uncertainty, resample the four starts within each spatial stratum with replacement and keep all model, target and reward outcomes paired within each draw. The resulting intervals describe variation over starts for these particular models and goals.

The saved replay has observed puck positions for reward inference. The simulator exposes true puck positions for outcome scoring. End-of-step scoring can miss a puck that passes through a goal disk between control steps.

## Results

| Checkpoint | Juggling 5 / 10 cm | Sparse 5 / 10 cm | Gaussian potential 5 / 10 cm |
|---|---:|---:|---:|
| Full seed 0, 29.25M | 16.44% / 26.84% | 11.64% / 20.12% | 3.48% / 5.40% |
| Full seed 1, 29.50M | 22.44% / 35.40% | 16.76% / 27.36% | 3.72% / 5.60% |
| Full seed 2, 27.75M | 12.92% / 20.04% | 13.56% / 21.56% | 1.48% / 2.56% |
| Mean | **17.27% / 27.43%** | **13.99% / 23.01%** | **2.89% / 4.52%** |

At 5 cm, sparse beat potential by 11.09 percentage points (paired 95% interval 10.08 to 12.07), and trailed juggling by 3.28 points (−4.84 to −1.67). Sparse did improve the two farthest rows on average. Farthest-row hit rates were 11.73% sparse and 9.13% juggling, and the next row was 15.13% sparse and 12.93% juggling. Across the whole grid, the sparse latent hit its assigned target 13.99% of the time and other targets 14.44% on average. The Gaussian potential rates were 2.89% and 2.84%. These comparisons show little evidence of reliable point selection.

Average contact rates were 94.0% for juggling, 90.7% for sparse and 69.7% for potential. Each sparse goal had 612–1,651 nonzero samples across checkpoints. Approximately 253,500 of 300,000 replay rows per checkpoint showed a visible puck in both observations.

The experiment compares standalone transition potential against sparse reward. In an unmasked trajectory the discounted potential terms telescope, so the potential alone mainly encodes endpoints. A Gaussian next-state score or potential added to a target reward would be a different evaluation.

[Per-target heatmaps](../assets/experiments/E070/success_heatmaps.png)

## Reproduction

On a node with the source checkpoints mounted, use the frozen evaluator with three CPU workers.

```bash
source_root=/datastor2/mrudolph/air-hockey-rl-runs/fb/scratch_20261127
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m scripts.fb.compare_puck_goal_rewards \
  --workers 3 \
  --checkpoints "$source_root/full_s0/checkpoints/step_029250000" \
                "$source_root/full_s1/checkpoints/step_029500000" \
                "$source_root/full_s2/checkpoints/step_027750000" \
  --output runs/fb/puck_goal_rewards_reproduction
```

The result bundle is `/datastor2/mrudolph/air-hockey-rl-runs/fb/puck_goal_rewards_20261130/`. It contains the start manifest, inferred latents, per-episode distances, summary, paired statistics and the verification script. Run `.venv/bin/python <bundle>/verify_results.py <bundle>` to reconstruct and check every score against the raw rollout records.
