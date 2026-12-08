# Training docs

TD3 is the active training algorithm. PPO/SAC paths exist as legacy (see `architecture.md` for the boundary). Real-robot training uses the async pipeline; sim training uses the synchronous vec-env script.

> **Sim2sim / sim2real training strategy (2026-05-11 onward):** new source policies that need to transfer are trained with **environment-parameter randomization** via `scripts/td3/td3_training_dr.py` ([`configs/td3/zeroshot_paramrand/td3_paramrand_pm25.yaml`](../../../configs/td3/zeroshot_paramrand/td3_paramrand_pm25.yaml)). The earlier engineered-randomization stack has been deprecated and removed from the env. See [`sim2sim.md`](sim2sim.md) for the strategy overview. The residual fine-tune recipe ([`residual-rl-recipe.md`](residual-rl-recipe.md)) remains valid as a complementary adaptation step on top of a paramrand-trained source.

## Overview / reference

| Doc | What it covers |
|-----|----------------|
| [`architecture.md`](architecture.md) | Active code paths, legacy folders, where each topic lives |
| [`td3-algorithm.md`](td3-algorithm.md) | h-transform, single-head critic, actor objective |
| [`network-architecture.md`](network-architecture.md) | `ResidualMLPTrunk`, `TD3QNetwork`, `DeterministicAgent` shapes |

## Runtime behavior

| Doc | What it covers |
|-----|----------------|
| [`reward-shaping.md`](reward-shaping.md) | Reward composition (env base reward + survival bonus) |
| [`replay-and-episodes.md`](replay-and-episodes.md) | PER, success/failure partitions, episode staging |
| [`checkpointing.md`](checkpointing.md) | Schema, resume vs fine-tune, migrations, real-world async resume |
| [`monitoring.md`](monitoring.md) | TensorBoard scalar reference, console layout, rolling windows |
| [`training-throughput.md`](training-throughput.md) | Where sim-training wall-clock goes, the 2026-09 speedups (CUDA-graph updates, CPU rollout, async eval), knobs, and what is left |

## Configs

A reader picking which YAML to use should start with the doc closest to their goal:

| Doc | Scope |
|-----|-------|
| [`td3-configs.md`](td3-configs.md) | Sim TD3 args YAMLs (`configs/td3/`) |
| [`td3-real-world-configs.md`](td3-real-world-configs.md) | Real-robot async configs (`configs/td3_real_world/`) |
| [`sim-env-configs.md`](sim-env-configs.md) | Box2D sim env YAMLs (`configs/new_juggle/`) |

## Recipes (end-to-end procedures)

| Doc | When to use |
|-----|-------------|
| [`td3-juggling-design-decisions.md`](td3-juggling-design-decisions.md) | Map of every sim, perception, observation, DR, algorithm, exploration and training decision behind TD3 juggling, with the evidence for each and the sim config history |
| [`residual-rl-recipe.md`](residual-rl-recipe.md) | Residual fine-tune for sim2sim or sim2real (must read before launching) |
| [`sim2sim.md`](sim2sim.md) | Cross-sim transfer testing protocol |
| [`rma-baseline.md`](rma-baseline.md) | RMA (Rapid Motor Adaptation) sim2real baseline on the canonical DR with TD3: two-phase recipe, fidelity to the paper, TD3-vs-PPO assessment, latent-fit + paired policy metrics (`scripts/rma/`) |
| [`real-world-eval-pipeline.md`](real-world-eval-pipeline.md) | Frozen-policy eval for all five canonical tasks: agent dispatch (`--agent td3 / sgcrl`), task hooks (per-task reset strategy — puck FSM vs paddle reposition — plus metrics), per-task real configs, output schema |
| [`teleop-eval-baseline.md`](teleop-eval-baseline.md) | Human-baseline mouse-paddle eval for the paper user study |

## Ablation reports

| Doc | Findings |
|-----|----------|
| [`td3-ablations-updates-and-depth.md`](td3-ablations-updates-and-depth.md) | Update count and network depth — the basis for `td3_recommended_top50_hist2.yaml` defaults |
| [`td3-exploration-ablations.md`](td3-exploration-ablations.md) | Warm-start and bootstrap-forcing exploration variants |

## Other

| Doc | Use |
|-----|-----|
| [`box2d-env-usage.md`](box2d-env-usage.md) | External-user guide: bring your own RL algo, use the Box2D env directly |
