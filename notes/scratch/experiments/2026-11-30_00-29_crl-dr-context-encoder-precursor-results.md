# CRL (jg0, all4) under ±25 % DR on 10 parameters, with and without a dynamics context: precursor results

- **Date**: 2026-11-30 00:29 UTC start (runs 2026-11-29 18:29–22:43 CST)
- **Status**: done
- **Setup / smoke tests / deviations**: [`2026-11-29_21-00_crl-dr-context-encoder-precursor-setup.md`](2026-11-29_21-00_crl-dr-context-encoder-precursor-setup.md)
- **Run dirs**: `runs/crl/jg0_dr_context/<arm>_s{0,1}/` (train.log, tb/, final_eval.json, best_policy + policy_00{10..50}M checkpoints with `_encoder`); summary `runs/crl/jg0_dr_context/summary.md`, plots `runs/crl/jg0_dr_context/plots/`
- **Configs**: `configs/crl/jg0_dr_context/{baseline,ctx_critic,ctx_actor_critic,oracle_actor_critic}.yaml`, launched with `SEEDS="0 1" EXTRA="matmul_precision=high" scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh`

## Question

Spec section 11.1. Can CRL be trained under ±25 % DR when its critic (or critic and actor) is conditioned on a learned
dynamics context h? Does that transfer in distribution but not out of distribution?

## Setup

4 arms × 2 seeds × 50M env steps, run concurrently on one GH200 under MPS, `matmul_precision: high`. Wall clock:
3.7 h (no encoder) and 4.1 h (encoder).

hit10 = the puck comes within 10 cm of the lattice goal during the 600-step episode. The final eval covers:
- test_id: 64 held-out sets inside ±25 %
- ood_all: 64 sets with every parameter 30–50 % off
- ood_axis: 19 sets with one parameter at ±40 %
- nominal: the centre
Each set is run on 35 goals × 2 launches. "Best" is the checkpoint chosen on a separate 16-set val_id eval.

## Results

Mean ± std over 2 seeds; hit10 / drop / stop in %.

**Best checkpoint (selected on val_id; reached at 4–8M steps, baseline s1 at 20M):**

| arm | test_id hit10 | ood_all hit10 | ood_axis hit10 | nominal hit10 | test_id drop | ood_all drop | test_id stop |
|---|---|---|---|---|---|---|---|
| baseline | 57.1 ± 2.9 | **57.0 ± 1.2** | 56.1 ± 10.2 | 55.0 ± 16.4 | 61.5 ± 0.8 | 67.0 ± 3.8 | 7.0 ± 3.0 |
| h → critic | **61.3 ± 0.8** | **58.3 ± 0.0** | 72.6 ± 1.3 | 84.3 ± 1.4 | 52.6 ± 1.6 | 66.1 ± 0.5 | 10.0 ± 1.0 |
| h → actor + critic | **61.2 ± 0.6** | 55.9 ± 1.3 | 70.2 ± 0.9 | 77.9 ± 7.9 | **45.5 ± 0.7** | **54.1 ± 3.6** | **18.5 ± 0.6** |
| oracle → actor + critic | 59.2 ± 2.3 | 41.2 ± 0.7 | 72.8 ± 2.0 | 89.3 ± 2.1 | 51.6 ± 1.6 | 90.3 ± 0.4 | 9.7 ± 1.3 |
| *ref: all4 trained without DR* | *58.7* | *45.9* | *71.4* | *100* | *61.1* | *83.9* | *8.2* |

**Final checkpoint (50M):**

| arm | test_id hit10 | ood_all hit10 | ood_axis hit10 | nominal hit10 | test_id drop | ood_all drop |
|---|---|---|---|---|---|---|
| baseline | 48.9 ± 1.4 | 52.9 ± 0.1 | 41.0 ± 5.1 | 38.6 ± 8.6 | 67.7 ± 3.8 | 75.9 ± 1.1 |
| h → critic | 39.7 ± 0.5 | 46.7 ± 0.3 | 34.9 ± 0.5 | 32.1 ± 0.7 | 71.6 ± 1.3 | 74.9 ± 1.1 |
| h → actor + critic | 39.4 ± 0.2 | 38.2 ± 1.0 | 38.2 ± 1.6 | 36.4 ± 2.1 | 68.4 ± 1.8 | 83.4 ± 2.0 |
| oracle → actor + critic | 41.2 ± 1.1 | 34.2 ± 0.6 | 38.0 ± 1.8 | 35.0 ± 2.1 | 78.4 ± 1.8 | 95.1 ± 0.1 |

### Training dynamics (`plots/eval_hit10.png`, `plots/collect.png`)

- **Every arm peaks at 4–8M and then degrades.** val_id hit10 for the context and oracle arms falls from about 0.60
  to 0.37–0.42 by 50M. The baseline holds about 0.50–0.55.
- **The training lanes are flat from 4M to 50M in every arm**: episode length 90–120 steps, 87–90 % of episodes end in a
  drop, collect hit10 0.17–0.19. Without DR the same trainer reaches 450–550 steps, 45 % drops and 0.6–0.7 hit10 by
  8–10M (setup note). Under this DR the policy never learns to keep the puck in play while it explores, so the
  hindsight replay is dominated by short, dropped episodes.

### Encoder (`plots/encoder.png`, `plots/h_drift.png`)

- **Eval held-out prediction MSE** (context from a random pre-roll, queries from the scored episode), final
  checkpoint, own h vs another set's h:
  - test_id: 0.067–0.073 vs 1.15–1.50
  - ood_axis: 0.08–0.09 vs 0.8–1.5
  - ood_all: 0.26–0.62 vs 4.7–9.6
  So h carries real dynamics information, and the encoder's own error is 4–9× higher OOD.
- **Linear-probe R² of each parameter from h** (50M; the same in all 4 runs to within ±0.05): paddle_damping 0.98,
  gravity 0.46–0.48, paddle_density 0.17–0.27, pid_kp 0.19–0.22, all others ≤ 0. Mean R² rose from 0.09 to 0.15 over
  training. The puck restitution, wall restitution and damping parameters, and pid_ki, are not identified by one-step
  prediction.
- **σ collapses to 5e-5** (kl_coef 0, as the spec anticipates).
- **h keeps shrinking:** ‖h‖ on fixed probe contexts falls from about 9.5 to 1.5 over training, and the spread
  between parameter sets from 0.70 to 0.35. Per-round drift is 3–4 %. The critic and actor see a context input whose
  scale keeps falling. There is no normalization between the encoder and jg0's first Dense layer.

## Conclusion

1. **CRL under ±25 % DR on all 10 parameters does not learn a good goal-reaching policy in this setup, with or
   without context.** Every arm stalls at roughly the level of the all4 policy trained without DR (test_id 57–61 %
   vs 58.7 %), and the training lanes never get past ~100-step episodes. The DR range and parameter set look too
   aggressive for the precursor question (spec 11.3).
2. **At the best checkpoints, context helps modestly in distribution.** h → critic and h → actor + critic reach
   61 % vs 57 % test_id hit10. h → actor + critic also drops far less (45.5 % vs 61.5 %) and stops on target more
   (18.5 % vs 7.0 %). Seed spreads are tight (±0.6–2.9), but n = 2 and the hit10 gap is about 1.4 baseline-stds.
   Context also improves ood_axis (70–73 % vs 56 %) and nominal (78–89 % vs 55 %).
3. **OOD with all parameters off, explicit dynamics conditioning hurts, and it hurts more the more exact it is.**
   ood_all is 41 % for the oracle vs 57 % baseline, with 90 % drops. The learned h is 56–58 %. This matches the
   "ID yes, OOD no" hypothesis for the oracle. The learned h, which identifies mostly paddle dynamics, degrades
   about as gracefully as no context.
4. **The context arms decline more with continued training than the baseline does.** By 50M they are below it
   (39–41 % vs 49 %). Candidate causes, untested: the shrinking-scale, unnormalized h input; the extra input making
   the critic easier to overfit to a replay of short failed episodes; the stalled data distribution. Even the
   oracle, whose input never drifts, declines (59 → 41 %), so encoder drift is not the only cause.
5. **The encoder works as specified, but one-step next-state prediction identifies only part of the dynamics:**
   paddle damping (well), gravity (partly), and almost nothing about restitution or damping of the puck.

## Next (not started; the user decides)

- Smaller DR range or fewer parameters (spec 11.3) so that the no-context baseline itself learns sustained play
  under DR. Without that, the context question is confounded by the stalled data.
- Normalize h (LayerNorm or a fixed standardization) before it enters jg0, and/or pre-train then freeze the encoder
  (the paper's separate-stage schedule, spec section 7), to remove the moving, shrinking input.
- More seeds (third seed per arm: `SEEDS=2` on the launcher), and early stopping, since the best checkpoints are
  at 4–8M.
- Section 11.2 has not been started. If it proceeds, the natural pre-trained policy is the h → actor + critic best
  checkpoint (`runs/crl/jg0_dr_context/ctx_actor_critic_s*/best_policy.msgpack` + `_encoder`).
