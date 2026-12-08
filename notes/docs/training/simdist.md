# SimDist: clean juggling sim → original sysid-v2 hist4 sim

Port of **Simulation Distillation** (Levy, Westenbroek et al., RSS 2026, arXiv 2603.15759, code
github.com/CLeARoboticsLab/simdist, JAX). It is used here for sim2sim transfer: the clean sustained-juggling sim is the source, and the original sim of commit 94acd81 is the target. Code: `scripts/simdist/`. Tests: `.venv/bin/python -m unittest scripts.simdist.tests.test_simdist`.

## Idea

The method does not finetune the TD3 policy. It distills the simulator into a latent world model whose reward, value and encoder transfer unchanged. Only the latent dynamics model adapts to the new system, using supervised prediction losses on target data. The planner uses MPPI over the world model, with base-policy proposals and a terminal value. The paper attributes RL finetuning collapse to updating representation, value and action selection at once from little data.

| Piece | Reference | Here |
|---|---|---|
| Expert + sub-optimal data, windowed action noise | `generate_data.py`, `config/generate_data.yaml` | `generate_data.py`: expert w.p. 0.5, otherwise a uniformly drawn intermediate checkpoint, the warm-start actor, or a random policy. Noise on for U[1,5] steps, off for U[5,20], per-episode std log-U[0.05, 0.8], never on w.p. 0.025. 50 % of episodes use the ±25 % 3-parameter physics DR. |
| Value labels from the expert's value function | `record_pre_step_value` | `V_e(o) = min_i h⁻¹(Q_i(o, π_e(o)))` from the TD3 twin critics. Terminal observations are labelled 0. |
| Encoder E, history tokens, chunked transformer dynamics, transformer reward / value heads, BC policy head | `modeling/models.py`, `encoders.py` | `world_model.py`. The height-map encoder and command inputs are removed. Defaults: H = 5, T = 10 (0.5 s), latent dimension 128. |
| Loss: stop-gradient latent consistency, reward, value, BC on expert steps up to the first non-expert step, no reconstruction | `modeling/losses.py` (weights 1/1/1/4) | Same weights. Latent targets are encoded deterministically. |
| Noise augmentation of inputs | `dataset.augmentations.add_noise` | `data.augment_batch`: puck noise (σ 0.01), occlusion holds (rate 0.05), and half-step re-timing (see the decisions below). |
| MPPI with noised base-policy proposals, `R = Σγᵏr̂ + γᵀV̂` | `control/mppi.py` | `planner.MPPIAgent`: 256 samples, 64 policy proposals, 4 iterations, 64 elites, temperature 0.5, initial std 0.5, γ equal to the expert's (0.995). It is batched over parallel envs. |
| Adaptation: frozen encoder / reward / value / policy; finetune the `dynamics` transformer on target data; collect → finetune loop | `finetune_model.py`, `heads/world_model_dynamics_only.yaml`, paper Algorithm 1 | `adapt_online.py`: J rounds of M MPPI episodes. After each round it finetunes on all target data, with early stopping on held-out target episodes. Round 0 is zero-shot. No target rewards are used. |

## Decisions that differ from, or are not given by, the paper

1. **Termination head.** The paper does not have one. Juggling ends when the puck is lost, and the dataset holds no states after that point. Without a termination head, the planner would value a dropped puck by extrapolating latents. The `done` head predicts P(episode ends at step k). Returns are weighted by the predicted survival probability. The head is frozen at adaptation. Use `--no-done-head` for the exact SimDist head set.
2. **The target's 25 ms observation delay is dynamics, not just sensing.** With only `enable_observation_delay` switched on, the clean expert acts on clean observations yet falls from 1605 ± 263 to 132 ± 24 steps (10 seeds, ± SE). The delay splits each control step, so the PID also runs mid-step. The delay is therefore **not** randomized in the source data; it stays part of the gap that adaptation must close.
3. **Half-step re-timing augmentation.** The target's delay plus legacy history sampling changes the observation contract. The 5 frames are 25 ms apart and the newest is 25 ms stale: `[m(t-3,t-2), t-2, m(t-2,t-1), t-1, m(t-1,t)]`, with m the midpoint, verified against the env. The encoder is frozen at adaptation, so 25 % of the training windows are re-timed this way from clean data (`--p-half-step`). Puck noise and occlusion holds are applied the same way, to inputs only. This step uses knowledge of the target's sensor format, but not of its dynamics. Set all `--p-*` to 0 to remove the augmentation.
4. **Source sim.** `configs/new_juggle/sustained/clean_upper.yaml`, with experts from the `clean_upper` + γ 0.995 + 1M-step recipe (`scripts/td3/run_clean_juggle_seeds.sh`). The expert with the longest source survival is kept.
5. **Target sim.** `configs/new_juggle/sysid_v2_hist4.yaml`, unchanged since 94acd81: hist_len 4 smoothing, puck noise, occlusions, 25 ms delay with interpolation, legacy history sampling. The only Box2D change since 94acd81 is the opt-in `history_sample_once_per_step`, which this config leaves off. One difference is not in the Box2D code: since 4a64790 a puck loss is `terminated` rather than `truncated`. This affects only how episodes are labelled. Episodes are capped at `--horizon` (2000) instead of 250 so that sustained juggling is measurable.
6. **Compute.** Attention dropout is 0 (the paper uses 0.05), because the dropout fused-attention backward is about 2× slower on these Turing GPUs. The training step is compiled. With sampling, augmentation and evals it measured 38 ms per update at batch 512, so 100k updates take about 65 min. The paper does not give finetuning hyperparameters. The values here are batch 64, lr 1e-4, at most 5000 steps per round, validation every 250 steps, patience 4.

## Validation so far (2026-10-27, `runs/simdist/validation/`)

The expert was `runs/td3/clean_juggle_g0995/seed4`. Evaluation used 2000-step episodes, n = 20, mean ± SE. In the source sim it reached 2000 ± 0 steps (24.9 juggles). In the target sim it reached 96.7 ± 20.1 steps (0.8 juggles); this is the gap.

A deliberately small world model (1M data steps, 15k updates) was evaluated in the **source** sim with 1000-step episodes, n = 10. Its BC policy head alone reached 199 ± 57 steps. MPPI reached 110 ± 19 steps with the defaults and 150–155 ± 32 with policy-heavy sampling (64 random + 256 policy samples). With this model, planning does not beat the base policy yet. Before adapting a full-scale model, check that its MPPI is at least as good as `wm_policy` in the source sim.

## Commands

```bash
GPUS="0 1" bash scripts/simdist/run_pipeline.sh          # TD3 experts -> select -> data -> world model -> zero-shot evals
.venv/bin/python -m scripts.simdist.adapt_online --wm runs/simdist/clean_to_hist4/wm/best.pt \
    --out runs/simdist/clean_to_hist4/adapt --device cuda:0
```

`adapt_online` writes `log.json`, with per-round collection summaries (mean ± SE) and finetuning losses. It also writes TensorBoard scalars (`online/*`, `finetune*/`), `wm_round<r>.pt`, and `d_real.npz`. Baseline: `scripts.simdist.evaluate --agent expert --env target` (the TD3 expert zero-shot).
