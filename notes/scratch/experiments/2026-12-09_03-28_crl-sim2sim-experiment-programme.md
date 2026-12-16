# CRL sim2sim adaptation programme: settings, target sets, housekeeping, update-rule screen and data scaling (plan)

- **Date**: 2026-12-09 03:28 UTC (plan written; nothing run yet)
- **Status**: planned
- **Follows**: [2026-12-03_08-39](2026-12-03_08-39_crl-11-2-many-targets-matched-control.md) (11.2, 50 in-distribution
  targets), [2026-12-08_22-09](2026-12-08_22-09_crl-11-3-residual-actor-adaptation.md) (11.3, residual actor)
- **Inputs**: Box A and its feasibility probes
  [2026-11-30_06-20](2026-11-30_06-20_dr-feasibility-box-and-specialists.md); Box A DR policies and specialists
  [2026-11-30_11-55](2026-11-30_11-55_crl-dr-feasible-box-arms-vs-specialists.md); clean ("all4") sim
  `configs/crl/jg0_ablations_50M/jg0_all4.yaml`; CRL from scratch in the noisy sim
  [2026-11-15_04-43](2026-11-15_04-43_crl-paper-vs-c0-new-sim.md)

## Question

Project hypothesis: fine-tuning a sim-pretrained unsupervised (goal-conditioned CRL) policy on a subset of tasks in a
new environment improves the tasks withheld from fine-tuning. 11.2 and 11.3 tested this only on in-distribution
targets, where the pretrained policy was already within ~2 points of its source performance, and no update rule lifted
the held-out goals. Before comparing more update rules, we need:

1. **Settings with real headroom.** The gap between the pretrained policy and a target-trained ceiling must be large.
2. **Enough targets** to say whether an idea works on most environments, not just on average.
3. **Interpretable measurements**: train vs test curves from fresh rollouts, controls and ceilings in every run.

Then: try a set of update rules with statistical power, find one that opens a gap, and measure where fine-tuning
saturates with more target data.

## Standing rules (all experiments below)

- **5 pretrained CRL seeds** with domain randomization (DR) on the clean sim, each with a saved warm buffer.
- **≥ 20 target environments** per target set, fixed once in a JSON file with its seeds and reused everywhere.
- **Goals:** adapt on the 15 LEFT lattice goals, hold out the 15 RIGHT goals; hit10 = puck within 10 cm.
- **Every run reports:** source, before, adapted, a matched no-target control, and a ceiling (specialist /
  target generalist).
- **Arms:** baseline + h → critic. h → actor + critic has been the weakest arm in 11.1, 11.2 and 11.3, and the oracle
  is not deployable. *(decision pending)*
- **Statistics:** seeds are the unit; paired Δ per target; t 95 % CI over runs; also report **the fraction of targets
  that improve**.
- Placement and storage follow the usual rules: only fully idle GPUs (~4 MiB); everything under `/datastor2/rohanp`.

## Settings

| setting | pretrain on | target environments (≥ 20) | ceiling |
|---|---|---|---|
| **S1-ID: clean → clean, in distribution** | Box A core (new pretraining, E3) | Box A core, not in pretraining's training sets | CRL specialists in the target environment |
| **S1-OOD: clean → clean, out of distribution** | same policies as S1-ID | Box A edge band, graded k = 1 / 3 / 10 | same |
| **S2: clean → noisy** | full Box A (3 existing seeds + 2 new) | Box A parameters in the noisy sim | CRL specialists or a noisy-sim target generalist |

S2 can start now, because its pretrained policies exist. S1 needs the new core-box pretraining (E3), which can run in
parallel.

### Box A partition (S1)

**Recommendation:** the central 60 % of each parameter's Box A range is in distribution (box coordinate |u| ≤ 0.6).
The outer 20 % on each side is out of distribution (0.6 < |u| ≤ 1).

| parameter | Box A | ID core | OOD bands |
|---|---|---|---|
| paddle_density | 2250 – 3750 | 2550 – 3450 | 2250 – 2550 and 3450 – 3750 |
| puck_damping | 0.0825 – 0.1375 | 0.0935 – 0.1265 | 0.0825 – 0.0935 and 0.1265 – 0.1375 |
| gravity | −0.9125 – −0.5475 | −0.8395 – −0.6205 | −0.9125 – −0.8395 and −0.6205 – −0.5475 |
| side_wall_restitution | 0.675 – 1.0 | 0.74 – 0.935 | 0.675 – 0.74 and 0.935 – 1.0 |
| end_wall_restitution | 0.4125 – 0.6875 | 0.4675 – 0.6325 | 0.4125 – 0.4675 and 0.6325 – 0.6875 |
| puck_restitution | 1.073 – 1.578 | 1.174 – 1.477 | 1.073 – 1.174 and 1.477 – 1.578 |
| pid_kp | 6778.5 – 11297.5 | 7682 – 10394 | 6778.5 – 7682 and 10394 – 11297.5 |
| pid_ki | 1446.5 – 2410.9 | 1639 – 2218 | 1446.5 – 1639 and 2218 – 2410.9 |
| paddle_damping | 12.75 – 15.0 | 13.2 – 14.55 | 12.75 – 13.2 and 14.55 – 15.0 |
| puck_density | 2250 – 3750 | 2550 – 3450 | 2250 – 2550 and 3450 – 3750 |

- **OOD targets are graded by k, the number of parameters in the edge band** (k = 1, 3, 10; the others are drawn
  from the core). This gives a distance axis: does adaptation help more the further out a target is?
  - Do not sample OOD targets uniformly from Box A. The core is only 0.6¹⁰ ≈ 0.6 % of Box A's volume, so almost every
    uniform sample would have some parameter in an edge band.
  - Suggested: 20 ID targets, and 20 OOD targets split 7 / 7 / 6 over k = 1 / 3 / 10.
- **Feasibility in the clean sim holds by construction.** All 1024 corners of Box A pass both probes
  (paddle mobility ≥ 17.7 cm, puck reach OK; 2026-11-30 note), and the probes are monotone in each parameter. So the
  worst point of any box is a corner, and every sub-box of Box A (core and edge bands) passes too. Specialists solved
  Box A's worst corners at 90–97 %.
- **Alternatives:**
  - Core width 50 %: a bigger OOD band, but less pretraining diversity.
  - Keep full-Box-A pretraining and put OOD *beyond* Box A (e.g. paddle_damping 15–16, puck_restitution down to −25 %;
    specialists ~80 % there). No re-pretraining, but "out of distribution" and "harder" become confounded.

### Noisy sim (S2)

- **Clean sim = `jg0_all4` sim settings:** `sim_overrides: {hist_len: 1, puck_noise: false}` and `action_latency: 0`,
  on top of `configs/new_juggle/sysid_v2_hist4_realplant.yaml`.
- **Noisy sim = the same base with the three sim settings back on:** hist_len 4 (action smoothing), action latency 2,
  puck_noise true. The fourth all4 change, batch size 256 → 2048, is a learner setting and stays at 2048.
- **Box A must be re-probed in the noisy sim before sampling targets.** Smoothing and latency slow the paddle's
  response, and paddle mobility is the quantity that defined Box A. The feasibility probes ran with hist_len 1,
  latency 0 and occlusions off. The corner probes (`scripts/goal_conditioned_rl/dr_feasibility.py`) are cheap and run
  on CPU; they need a sim-override switch. Drop or shrink corners that fail before drawing the 20 S2 targets.
- **Target environments:** ≥ 20 Box A samples in the noisy sim. A single target environment would overfit the result
  to that one environment.
- **TD3 cannot be the ceiling.** The noisy-sim TD3 policies juggle and are not goal-conditioned, so they have no hit10.
  The ceiling must solve the same task:
  - per-target CRL specialists (~12.5M steps each); or
  - one **target generalist**: CRL DR trained from scratch in the noisy sim over Box A. One run per seed covers the
    whole target set.
  - Reference: CRL from scratch in the noisy sim at nominal parameters reached 60–64 % hit10
    ([2026-11-15](2026-11-15_04-43_crl-paper-vs-c0-new-sim.md)).

## E0: Housekeeping (infrastructure, no results)

1. **Train vs test curves during fine-tuning.** Use a log-spaced schedule matching E4 (0, 20k, 50k, 200k, 500k, 2M,
   5M, 20M target steps). Every point comes from fresh rollouts, never from transitions used in training. Collection
   and evaluation seeds stay disjoint, and evaluation seeds are identical across conditions (matched).

   | curve | environment / goals | policy | what it measures |
   |---|---|---|---|
   | (a) train tasks | target, LEFT | deterministic, fresh launches | fit to the fine-tuning tasks |
   | (b) held-out tasks | target, RIGHT | deterministic, fresh launches | the hypothesis |
   | (c) forgetting | source val_id set | deterministic | loss of the generalist |
   | (d) collection hit10 | target, LEFT, training rollouts | stochastic | what training sees; plotted separately and labelled |
   | (e) critic validation loss | held-out target trajectories, never added to replay | — | direct critic overfitting check (InfoNCE; chance = log 2048 ≈ 7.62) |

   Use the same curves in pretraining: train environments vs val_id / test_id.
2. **Controls and ceilings in every run:** before; the matched no-target control (11.2's control drifted by about −5
   points, so adapted − before overstates harm); source; the ceiling from the table above.
3. **Pretrained policies:**
   - 2 more Box A seeds (seeds 3–4) for each arm, giving 5.
   - Warm buffers built as in `runs/crl/adapt_11_2_warm2`: 1M steps of the frozen best policy over its training
     environments, sanity-checked against pretraining test_id.
   - Don't use the end-of-run replay. Best checkpoints come at 4–12M steps while runs continue to 16–24M, so that
     buffer would not match the policy.
4. **Reporting template:** one summary script per experiment, giving per-target paired Δ, fraction of targets
   improved, pooled and per-arm CIs, and the train vs test curve figure.

## E1: Is there a gap to close? (before testing any fix)

For each target set (S1-ID, S1-OOD, S2), measure before, the ceiling and the no-target control on all ≥ 20 targets.

- **Gate:** a setting counts only if the ceiling is clearly above before (≥ ~10 points of hit10).
- **Expectation:** S2 and S1-OOD qualify; S1-ID may not. In 11.2, before was ~2 points below source over 50 ID
  targets, which would explain why no update rule could show a gain there.

## E2: Update-rule screen at 20k target steps

Run the screen first on S2 (most headroom expected): h → critic × 5 seeds × 20 targets, LEFT adapted / RIGHT held
out, eval as in E0. Components that can be trained or frozen: φ (state-action encoder), ψ (goal encoder), actor,
context encoder, plus an optional residual actor.

| # | trained | frozen | question |
|---|---|---|---|
| 1 | everything (11.2 full update) | — | reference |
| 2 | φ, actor, context encoder | **ψ (goal encoder)** | the goal space does not depend on physics: does keeping it fixed protect RIGHT? |
| 3 | context encoder only | φ, ψ, actor | can adaptation come purely from inferring h? |
| 4 | φ, ψ | actor | does the critic alone (it picks the ensemble head at act time) move performance? |
| 5 | residual + φ, ψ (11.3b) | base actor | 11.3b with ≥ 20 targets |
| 6 | residual + φ | base actor, ψ | rows 2 + 5 combined |
| 7 | residual + fresh φ, ψ (11.3a) | base actor | must we keep the pretrained critic? (residual version) |
| 8 | full actor + fresh φ, ψ | — | the same question without the residual's ±0.15 cap |

- **Plus:** the matched no-target control.
- **Cost:** about 8 rows × 100 adaptations. At 11.3's rate (108 adaptations in 55 min on 4 GPUs) that's roughly 7 h
  per setting.
- **Then:** carry the top 2–3 rows to S1-ID and S1-OOD.
- **Background from 11.3:** a fresh critic with a frozen base cost ~9 points on both sides. The residual cap bounds the
  damage there (the fresh critic was verified as truly re-initialised: kernel correlation with the checkpoint ≈ 0,
  starting loss at chance). Row 8 tests the uncapped case.

## E3: Pretraining for S1 (core box)

- **Runs:** 5 seeds × 2 arms with DR over the Box A core (60 %), early stopping as in Box A (min 16M, patience 12M).
  Warm buffers as in E0.3. Validation and test sets are drawn inside the core.
- **Time:** the Box A runs stopped at 16–24M steps and took 2.7 h for 12 runs on lovelace. Expect longer on the midi
  A5500s; time a smoke run first.
- **Runs in parallel with E1/E2 on S2.**

## E4: Data scaling (when does fine-tuning saturate?)

- **Conditions:** the full update (row 1) + the best E2 row, ~5 targets × 5 seeds, on the setting(s) that passed E1.
- **One long run per (seed, target),** evaluated at 20k / 200k / 2M / 20M target steps (plus 50k, 500k, 5M for the
  curve's shape). Each budget is a prefix of the same run, which is valid as long as no schedule depends on the total
  budget.
- **Compare with a from-scratch specialist curve on the same step axis.** The question is where fine-tuning stops
  beating learning from scratch. Note that 20M target steps is already past where pretraining peaked (best checkpoints
  at 4–12M).
- **Design choices:**
  - Keep the update-to-data ratio fixed at 0.1 (as in 11.2: 2000 updates per 20k steps). Use many lanes above 2M
    (10 lanes are too slow).
  - The 1M FIFO buffer contains no source data after ~1M target steps, so fine-tuning becomes target-only. Either
    accept and mark that regime change, or keep a fixed fraction of source data in each batch.
  - Go to 50M only if 20M has not saturated. 25 runs × 20M ≈ 0.5B steps, roughly an overnight job (to be timed once
    E0 exists).

## Order and dependencies

1. **Now (CPU or currently idle GPUs):**
   - re-probe Box A in the noisy sim;
   - build the S2 and S1 target lists;
   - start the 2 extra Box A seeds and their buffers;
   - write the E0 evaluation hooks.
2. **Next:**
   - E1 on S2 (ceilings: noisy-sim target generalist / specialists);
   - start E3 pretraining in parallel.
3. **Then:**
   - E2 screen on S2 → top rows on S1-ID / S1-OOD once E3 finishes and E1 passes there.
4. **Last:**
   - E4 scaling on the setting(s) with a gap.

## Open decisions

1. Core width: 60 % (recommended) or 50 %.
2. Arms: baseline + h → critic only?
3. Ceilings: per-target specialists (~12.5M steps × 20+ targets per setting) or one target generalist per setting.
4. E4 above 1M steps: target-only replay, or a fixed source fraction?
