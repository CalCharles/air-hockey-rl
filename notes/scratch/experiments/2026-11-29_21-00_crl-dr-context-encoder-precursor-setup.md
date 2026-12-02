# CRL (jg0, all4) under ±25 % DR with a dynamics context encoder: implementation, smoke tests and time estimate

- **Date**: 2026-11-29 21:00 UTC start
- **Status**: done (results: `2026-11-30_00-29_crl-dr-context-encoder-precursor-results.md`)
- **Spec**: `Context Encoder (f_dyn) Spec for Implementation.md` (repo root), section 11.1
- **Run dirs**: `runs/crl/jg0_dr_context_smoke/` (smoke / throughput / diagnostics); full runs will go to `runs/crl/jg0_dr_context/`
- **Configs**: `configs/crl/jg0_dr_context/{base,baseline,ctx_critic,ctx_actor_critic,oracle_actor_critic}.yaml`
- **Code**: `scripts/goal_conditioned_rl/{train_jg0_dr,context_encoder,jg0_ctx,dr_params,summarize_jg0_dr_context,test_context_encoder}.py`, `scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh`

## Question

Can goal-reaching CRL (the colleague's jg0, all4 configuration) learn under ±25 % randomization of 10 physics
parameters when it is given a learned dynamics context vector h, and does that transfer in distribution (ID) but not
out of distribution (OOD)?

## Setup

- **Base**: the all4 ablation (`configs/crl/jg0_ablations_50M/jg0_all4.yaml`: batch 2048, 2000 updates/round,
  hist_len 1, latency 0, puck noise off). `jg0.py` and `train_jg0.py` are unchanged; `jg0_ctx.CtxLearner` reuses jg0
  and only splits the observation into the critic's and the actor's views. With no context it equals jg0 update for
  update (unit test).
- **DR** (`dr_params.py`): paddle_density, puck_damping, gravity, side/end wall restitution (capped at 1.0),
  puck_restitution, pid_kp, pid_ki, paddle_damping, puck_density, ±25 % around the realplant sysid values. One draw
  per lane per round, so env instance = (lane, round): 1000 transitions with the same physics, across episode resets.
  - **Holdout sets**: test_id has 64 Sobol points and val_id 16. Training draws reject a ball of box-L2 radius 1.13
    around each holdout point (15 % of the box).
  - **OOD sets**: ood_all has 64 sets, each with every parameter 30–50 % off in a random direction. ood_axis has 19
    sets, each with one parameter at ±40 %.
- **Arms**: baseline (no h), h → critic φ(s, a, h), h → actor + critic, oracle (true relative parameters) → actor +
  critic. h never enters ψ(g); it passes through stop_gradient (zero-gradient unit test).
- **Encoder**: as in the spec — no positional embeddings, pre-LN, mean pooling, reparameterized z, MSE, kl_coef 0 —
  plus the deviations listed below.
  - **Pre-roll**: every lane-round starts with T = 100 reward-free random-action steps (all arms). They are the
    context for acting, for the critic's h table and, at eval, for each eval instance.
- **Eval**: 5 × 7 lattice goals, 600 steps.
  - During training: val_id plus 16 ood_all sets. The best checkpoint is chosen on val_id hit10.
  - At the end: test_id, ood_all, ood_axis and nominal, with 2 launches each.

### Deviations from the spec

1. Token = [s, a, Δ, occlusion flags of s'] and target = Δ, where Δ is the change of the newest paddle/puck (x, y)
   frame, scaled. The 32-dim s' is mostly a shifted copy of s plus a_t, so full-s' MSE would be mostly trivial. This is
   the spec's continuous-task (s' − s) / scale.
2. Contexts are contiguous T-windows: the pre-roll window half the time, a random window otherwise. Held-out queries
   are ≥ 50 steps from the window. Random-subset contexts were tried first and leaked (see the results).
3. The pre-roll costs 10 % of each round's env steps (counted toward the 50M) for every arm. Its transitions go to
   the encoder only, not to the CRL replay (`preroll_in_replay: false`); see the addendum. The CRL replay gets 450k
   policy rows per round, so the replay instance slots rotate over 3 rounds.
4. env_workers is 12, down from 48, so that 12 runs share the 72 cores.
5. `matmul_precision` is a config key. The default `highest` is jg0's. The recommended setting is `high`, applied to
   every arm (see the results).

## Results (smoke tests)

- **Unit tests** (`python -m scripts.goal_conditioned_rl.test_context_encoder`): shuffle invariance of (μ, log σ),
  exactly zero CRL→encoder gradient (critic, actor and total; with and without actor conditioning), correct input
  views, ctx_dim 0 ≡ jg0. All pass.
- **Eval-path check**: the existing all4 no-DR best policy (`runs/crl/jg0_ablations_50M/jg0_all4_s0/best_policy.msgpack`)
  through the new eval (`runs/crl/jg0_dr_context_smoke/all4_nodr_policy_eval/`):

  | set | nominal | test_id | ood_all | ood_axis |
  |---|---|---|---|---|
  | hit10 | 100 % | 58.7 % | 45.9 % | 71.4 % |

  Under ID DR the result is bimodal: 45 % of parameter sets fall to the ~23 % floor. The worst single axes are
  gravity +40 %, puck_restitution −40 %, pid_kp −40 %, paddle_damping +40 % and puck_density +40 % (all 23 %).
- **Encoder leak (fixed)**: with random-subset contexts the training held-out MSE was 0.19 with its own h and 1.85 with
  another instance's h. On eval (context and queries from different episodes) it was 0.109 vs 0.126, and own-h was
  worse than shuffled on OOD. A query's s' was another context token's s, so the encoder was doing trajectory lookup.
  It is fixed by contiguous windows plus the query gap.
- **Encoder after the fix** (6 rounds, `runs/crl/jg0_dr_context_smoke/encsweep/`): eval MSE with own h vs shuffled h
  was 0.095 vs 0.129 (test_id) for d = 150 and 0.090 vs 0.109 for d = 16.
  - **Linear-probe R² of parameters from h** (d = 150): paddle_damping 0.93, gravity 0.22, all others ≤ 0.08. One-step
    prediction barely sees the puck parameters (±25 % gravity moves the puck ~0.2 mm per step against a ~6 mm residual).
  - **σ collapses** from 0.015 to 0.0004 by round 6 (kl_coef 0, as the spec warns).
- **Throughput** (GH200, MPS):

  | | train s / round | collect s / round |
  |---|---|---|
  | alone, baseline, `highest` | 36 | 12 |
  | alone, encoder arm, `highest` | 40 | 12 |
  | 12 runs at once, `highest` | 305 (no encoder) / 380 (encoder) | 30 |
  | 12 runs at once, `high` | 175 / 215 | 23 |

  MPS gives only ~1.3× aggregate (the batch-2048 update is already ~40 % GPU-busy). GPU memory is 2.0–2.3 GB per run.
- **Precision A/B without DR** (10M steps, seed 0): val hit10 by round (4 / 8 / 12 / 16 / 20) was
  0.23 / 0.55 / 0.65 / 0.77 / 0.66 for `highest` and 0.23 / 0.55 / 0.72 / 0.84 / 0.65 for `high`. There is no sign
  that `high` hurts. Both are slower than the original all4 run (0.15 / 0.83 / 0.85 / 0.79 / 0.90); pre-roll
  diagnostic: see the addendum.

## Addendum: the pre-roll must stay out of the CRL replay

No DR, `high`, 10M steps, val hit10 at rounds 4 / 8 / 12 / 16 / 20
(`runs/crl/jg0_dr_context_smoke/nodr_precision/`):

| variant | s0 | s1 |
|---|---|---|
| pre-roll 100 in the replay | 0.23 / 0.55 / 0.72 / 0.84 / 0.65 | 0.23 / 0.77 / 0.76 / 0.76 / 0.86 |
| no pre-roll | 0.23 / 0.83 / 0.90 / 0.88 / 0.90 | - |
| **pre-roll 100, excluded from the replay (adopted)** | 0.23 / 0.47 / 0.91 / 0.87 / **0.98** | 0.23 / 0.59 / 0.78 / 0.96 / **0.83** |
| original all4 (`train_jg0.py`) | 0.15 / 0.83 / 0.85 / 0.79 / 0.90 | - |

The random pre-roll episodes (~2.4 short drops per lane-round) diluted the hindsight replay. With them excluded,
learning matches all4 from round 12 on. Eval and the encoder are unchanged.

## Time estimate (12 runs at once, `high`, measured)

- **Encoder arms**: ~240 s per round (215 s train + 23 s collect). **No-encoder arms**: ~200 s per round.
- **Precursor at 50M** (100 rounds) + evals (~25 × 20 s) + final eval (~10 min): about **6.5–7 h** wall clock. The
  encoder arms are the critical path and speed up once the other arms finish. **At 30M**: about **4 h**.
- **Section 11.2**: pre-training = the ctx_actor_critic precursor checkpoints (same setup), so nothing extra if they
  are reused; otherwise ~1.7 h for 3 seeds concurrently. Fine-tuning with 20k transitions is a few minutes of updates
  plus before/after evals per seed: under 1 h in total for 3 seeds.

## Conclusion (so far)

The pipeline is ready. With 12 concurrent runs at `high`, 50M steps take about 5.6–6.7 h. The encoder identifies paddle
dynamics well and puck dynamics poorly; the oracle arm bounds what better identification could buy.

## Next

Full precursor (4 arms × 3 seeds) after the go-ahead; results in a new file.
