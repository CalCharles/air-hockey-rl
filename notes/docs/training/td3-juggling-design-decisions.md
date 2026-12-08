# TD3 juggling: the design decisions behind it

What was put together, from April to November 2026, to make TD3 juggle the puck in the Box2D sim and transfer to the
robot. Each row gives the decision, what it is, and the evidence; the experiment notes linked there are the source of
truth for the numbers. This page is a map, not a recipe: to launch a run, use the configs named under
[The three recipes](#the-three-recipes).

## The three recipes

| Recipe | TD3 args | Sim config | Episode cap | Result |
|---|---|---|---|---|
| Canonical TD3 (Apr–Sep) | [`td3_recommended_top50_hist2.yaml`](../../../configs/td3/td3_recommended_top50_hist2.yaml), DR version [`td3_paramrand_pm25.yaml`](../../../configs/td3/zeroshot_paramrand/td3_paramrand_pm25.yaml) | v1 [`sysid_best_params_hist2.yaml`](../../../configs/new_juggle/sysid_best_params_hist2.yaml), then v2 [`sysid_v2_hist2.yaml`](../../../configs/new_juggle/sysid_v2_hist2.yaml) | 250 | juggle return 116.8 ± 1.6 (DR, v1 hist2, 1 seed); hist4 on v2: 108.7 ± 8.6 (5 seeds) |
| Juggle ceiling (Oct 29) | [`final_privcritic_pretanh.yaml`](../../../configs/ceiling/final_privcritic_pretanh.yaml) | [`sysid_v2_hist4.yaml`](../../../configs/new_juggle/sysid_v2_hist4.yaml) | 2000 | 99.0 ± 0.4 % survive 10,000 steps (5 seeds); fails on the robot (sim paddle 2× too fast) |
| New sim, from scratch (Nov 3) | [`scratch_newsim.yaml`](../../../configs/ceiling/scratch_newsim.yaml) (cap7000 variant) | [`sysid_v2_hist4_realplant.yaml`](../../../configs/new_juggle/sysid_v2_hist4_realplant.yaml) + 2-step action latency | 7000 | 94.0 ± 1.5 % reach 10,000 steps (5 seeds, SWA actors) |

## 1. Simulator: match the real robot

| Decision | What it is | Evidence |
|---|---|---|
| Box2D 2-D table | Puck and paddle as rigid bodies; the paddle is driven by a PID controller toward a commanded target | [`simulator-essentials.md`](../environments/box2d/simulator-essentials.md) |
| System identification | v1 grid search (Apr) → v2 CMA-ES fits (Sep 19): gravity, puck damping, wall and paddle–puck restitution, PID gains | [`sysid/README.md`](../../../sysid/README.md); v2 campaign [`2026-09-19_01-50`](../../scratch/experiments/2026-09-19_01-50_sysid-v2-compiled-params-policy-campaign.md) |
| Action = displacement target | `a ∈ [-1, 1]²` scaled to ±0.26 m (x) / ±0.12 m (y) per step, fed to the PID, as on the robot | [`observation-action-spaces.md`](../environments/observation-action-spaces.md) |
| Action smoothing (`hist_len`) | Moving average of the last 2 or 4 commanded displacements before the PID (`_filter_update` in `airhockey/sims/airhockey_box2d.py`) | hist2 is canonical; hist4 matches the robot but scored lower in sim (juggle 94.5 vs 116.8): [`2026-09-04_22-19`](../../scratch/experiments/2026-09-04_22-19_hist4-smoothing-five-tasks.md) |
| Real workspace and table offsets | Paddle bounds (x −0.83…−0.45, y −0.33…0.39, `top_abs` 0.8), `center_offset_constant` | in `sysid_v2_hist4.yaml` since Oct 7 (commit `af73fbe`) |
| Real-plant paddle | Observation delay off (2 × 25 ms Box2D sub-steps made the paddle about 2× too fast), `pid_kp` 9038, plus 2 control steps of action latency outside the sim (`scripts/rma/action_latency.py`) | replayed real actions match the real paddle speed 1.00–1.08×; hist4 policies 94.0 ± 11.8 in sim vs 97.2 ± 13.7 on the robot: [`2026-10-30_17-40`](../../scratch/experiments/2026-10-30_17-40_ceiling-sim2real-paddle-plant-gap.md) |
| 20 Hz control | One action per 50 ms | matches the robot loop |

## 2. Perception realism

| Decision | What it is | Evidence |
|---|---|---|
| Puck position noise | Gaussian, σ = 1 cm (`puck_noise_std: 0.01`), redrawn every step | in every sim config since v1; robustness to camera noise |
| Puck occlusion | 5 % random per-step dropouts (`random_occlusion_rate: 0.05`); the last position is held with `valid = 0` | plain uniform rate since Sep 3 (commit `d1e75af`) |
| Observation delay / puck lag | 25 ms: whole-observation delay in v1/v2, puck-only lag (`puck_obs_lag_seconds`) in realplant | camera latency |
| Camera-latency test envs | 30–135 ms lag, 30 / 60 fps frame grids (`sysid_v2_hist4_puck_*.yaml`) | sim2sim tests only, not training defaults |
| Engineered noise stack (removed) | Per-collision noise, action attenuation, delay jitter, paddle-density fluctuation | deprecated in May in favour of parameter DR ([`sim2sim.md`](sim2sim.md)) |

## 3. Observations

| Decision | What it is | Evidence |
|---|---|---|
| History observation | Last 5 frames of paddle and puck (x, y, valid), 30 dims, so velocity can be inferred | canonical (`obs_type: history`) |
| Last action in the actor input | Actor sees obs + a₋₁ (32 dims) | `use_last_action_in_policy_state: true` |
| 50-step memory | Conv encoder over a 50-step window (`rma_mode: history`, `history_len: 50`) | the decisive lever: 80–97 % survival at 10k steps vs 0 % without ([`2026-10-29_00-09`](../../scratch/experiments/2026-10-29_00-09_juggle-ceiling-target-sim.md)); long-history DR also best on the v2 campaign juggle (197 vs 124) |
| Privileged critic | Critic also sees the true sim state (`history_privileged`) | part of the 99 % ceiling recipe ([`2026-10-29_07-49`](../../scratch/experiments/2026-10-29_07-49_juggle-ceiling-final-recipe.md)); the RMA comparison found the window, not the privileged latent, does most of the work ([`rma-baseline.md`](rma-baseline.md)) |

## 4. Domain randomization

| Decision | What it is | Evidence |
|---|---|---|
| ±25 % physics DR per reset | paddle density, puck damping, gravity (`scripts/td3/td3_training_dr.py`, `sim_paramrand_pm25.yaml`) | canonical sim2real source; juggle DR 116.8 vs sysid 83.4 on v1 hist2 ([`2026-09-04_22-19`](../../scratch/experiments/2026-09-04_22-19_hist4-smoothing-five-tasks.md)); kept in the new-sim recipe |
| Only 3 parameters | The full identified DR set was tried | never better than the 3-parameter set ([`2026-09-19_01-50`](../../scratch/experiments/2026-09-19_01-50_sysid-v2-compiled-params-policy-campaign.md)) |

## 5. TD3 algorithm

| Decision | What it is | Evidence |
|---|---|---|
| Transformed Bellman targets | Symlog-style h / h⁻¹ on Q for value-scale stability | [`td3-algorithm.md`](td3-algorithm.md) |
| Single-head critic | Dropped the dual-head critic and motion rewards (May 19); PPO + AMP stripped (May 11) | simplification |
| Actor loss × (1 − γ) | Keeps the actor gradient on a per-step scale | [`td3-algorithm.md`](td3-algorithm.md) |
| Update volume and depth | 2-layer, 64-wide nets; 25 critic / 6 actor updates per episode | 3.2× faster with the same or higher ceiling than 200 / 50 with 5 layers ([`td3-ablations-updates-and-depth.md`](td3-ablations-updates-and-depth.md)) |
| `q_weight_decay: 0` | No L2 on the critic | weight decay flattened Q on sparse tasks ([`2026-09-04_01-05`](../../scratch/experiments/2026-09-04_01-05_sparse-task-collapse-diagnosis.md)) |
| `single_replay_buffer: true` | One flat 1M buffer instead of the success/failure split | Sep 4 recipe ([`2026-09-04_04-50`](../../scratch/experiments/2026-09-04_04-50_five-tasks-new-recipe.md)) |
| PER | Prioritized replay (α 0.6) | canonical, but PER off was better for long episodes (358 vs 291 mean steps, [`2026-10-29_00-09`](../../scratch/experiments/2026-10-29_00-09_juggle-ceiling-target-sim.md)) |
| Fixed-step updates | `train_every_steps: 32` instead of updating at episode end | needed for long episodes ([`sustained-juggling.md`](sustained-juggling.md)) |
| Longer discount | γ 0.975 → 0.99 / 0.995 | needed once episodes run to thousands of steps |
| `actor_pre_tanh_penalty` | Penalizes pre-tanh actor outputs | fixed bang-bang saturation (a seed collapsed to constant (+1, −1) without it); action-change RMS 0.12–0.17 vs 0.48–0.81 ([`2026-10-29_07-49`](../../scratch/experiments/2026-10-29_07-49_juggle-ceiling-final-recipe.md)) |
| `actor_action_delta_penalty` | Soft penalty on action changes | sustained-juggling campaign (0.005) |
| Survival bonus / drop penalty | Optional extra reward terms | tried in the ceiling search, no clear gain |

## 6. Exploration

| Decision | What it is | Evidence |
|---|---|---|
| Gaussian noise 0.1 | Standard TD3 exploration | canonical |
| Exploration primitives | 5-step "stand still" or "same direction" macro-actions, 15 % → 5 % chance, y-direction emphasis | [`td3-primitives.md`](../exploration/td3-primitives.md) |
| No pre-learning bootstrap forcing (E4) | Primitives at the normal rate before learning starts | +15 return over the anchor (109 vs 94) and much faster to return 100 ([`td3-exploration-ablations.md`](td3-exploration-ablations.md)) |

## 7. Episodes and training procedure

| Decision | What it is | Evidence |
|---|---|---|
| Time limit ≠ failure | Truncation bootstraps; only a real drop sets `terminated` | Oct 21 fix ([`sustained-juggling.md`](sustained-juggling.md)) |
| Longer training episodes | Cap 250 → 2000 → 7000 | cap 7000: 94 % reach 10k; cap 2000: 63 % (one seed never took off) ([`2026-11-03_08-19`](../../scratch/experiments/2026-11-03_08-19_new-sim-from-scratch-convergence-cap7000.md)) |
| Train to convergence | 5–13M steps; stop when losses and return change < 10 % over the last 1M steps | same note |
| SWA of actor checkpoints | Average the actor over the last 40 % of training | 82 % → 94 % reach 10k (same note) |
| Seed policy | Screen 1 seed, confirm 3, report 5; select on held-out seeds | seed luck is large ([`2026-10-31_13-50`](../../scratch/experiments/2026-10-31_13-50_new-sim-best-source-5-seed-check.md)) |

## 8. Task and reward shaping

| Decision | What it is | Evidence |
|---|---|---|
| `puck_juggle_upper_half_reward` | Dense reward (about 0.5 per step) while the puck is in the upper half | [`reward-shaping.md`](reward-shaping.md) |
| Strike shaping (training only) | `shape_edge_coef`, `shape_edge_term_margin`, `shape_weak_coef`, `shape_pout_coef`: discourage top-edge pinning and weak hits | 0 % edge contacts vs 8 % for the original hist4 ([`2026-10-30_12-47`](../../scratch/experiments/2026-10-30_12-47_strike-shaping-edge-termination-5seeds.md)) |
| Edge-velocity fix (opt-in) | Removes the sim artifact where a paddle pinned at the edge still pushes the puck | [`2026-10-30_12-54`](../../scratch/experiments/2026-10-30_12-54_edge-velocity-fix-retrain.md) |

## 9. Engineering

- CUDA-graph updates, CPU rollouts and async checkpoint eval: about 10× faster training loop (Sep 3,
  [`training-throughput.md`](training-throughput.md)).
- `scripts/td3/run_experiments.py` and the `scripts/ceiling/` orchestrators for multi-GPU sweeps.

## What mattered most

Clearest measured effects, roughly in order:

1. A sim matched to the robot: sysid v2, then the real-plant paddle with 2-step latency. Without it, policies that
   juggle for 10,000 steps in sim fail on the robot.
2. The 50-step memory input.
3. Long episodes and training to convergence.
4. SWA of the actor.
5. The pre-tanh penalty against actor saturation.
6. `q_weight_decay: 0` and the exploration settings (no bootstrap forcing).

Puck noise, occlusion, smoothing and DR were adopted for sim2real robustness, not because they raised sim scores;
hist4 smoothing lowered them.

## Sim config history

| Date | Commit | Config | Change |
|---|---|---|---|
| 2026-04-13 | `c61733a` | `sysid_best_params.yaml` | v1 sysid (grid search), 25 ms observation delay, 1 cm noise, occlusions |
| 2026-05-11 | `964b33e` | `sysid_best_params_hist2.yaml` | `hist_len: 2`; canonical TD3 sim |
| 2026-05-21 | `f5db406` | `sysid_best_params_hist4.yaml` | `hist_len: 4`, `pid_kp` 7500, paddle density 3500 |
| 2026-09-03 | `d1e75af` | `sysid_best_params_hist2.yaml` | uniform 5 % occlusion |
| 2026-09-19 | `95ca254` | `sysid_v2_hist2.yaml` | sysid v2 (CMA-ES); canonical on `main` |
| 2026-10-02 | `0cd4cf6` | `sysid_v2_hist4.yaml` | v2 with `hist_len: 4` |
| 2026-10-07 | `af73fbe` | `sysid_v2_hist4.yaml` | real workspace bounds and table offsets |
| 2026-10-31 | `e1bc2fc` | `sysid_v2_hist4_realplant.yaml` | observation delay off, 25 ms puck lag, `pid_kp` 9038 (+ 2-step action latency outside the sim) |

## Related docs

- [`td3-algorithm.md`](td3-algorithm.md), [`td3-configs.md`](td3-configs.md), [`sim-env-configs.md`](sim-env-configs.md)
- [`sustained-juggling.md`](sustained-juggling.md), [`rma-baseline.md`](rma-baseline.md), [`sim2sim.md`](sim2sim.md)
