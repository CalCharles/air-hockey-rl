# CRL sim2sim plan v2: ID / OOD partition of Box A, 5-seed ID pretraining, S1-ID / S1-OOD / S2 adaptation with train / test curves, data scaling and per-target specialists

- **Date**: 2026-12-09 06:51 UTC (plan; nothing run yet). Revised the same day after review.
- **Status**: planned (round 1: pretraining, warm buffers, specialists; adaptation on hold)
- **Supersedes**: [2026-12-09_03-28](2026-12-09_03-28_crl-sim2sim-experiment-programme.md). Changes from that plan,
  agreed in discussion:
  - no matched no-target control;
  - S2 pretrains on the ID set too;
  - all 4 arms kept;
  - the update-rule screen (residual / freezing variants) is postponed;
  - data scaling is one study over every setting and arm;
  - ceilings are per-target specialists trained to a plateau.
- **Inputs**:
  - Box A and its feasibility probes: [2026-11-30_06-20](2026-11-30_06-20_dr-feasibility-box-and-specialists.md)
  - the 11.2 adaptation pipeline and warm buffers:
    [2026-12-02_22-46](2026-12-02_22-46_crl-11-2-saved-warm-buffer-redo.md),
    [2026-12-03_08-39](2026-12-03_08-39_crl-11-2-many-targets-matched-control.md)
  - 11.3 residual results: [2026-12-08_22-09](2026-12-08_22-09_crl-11-3-residual-actor-adaptation.md)

## Question

Does fine-tuning a sim-pretrained, goal-conditioned CRL policy (domain-randomized) on a subset of tasks (LEFT goals) in a
new environment improve the withheld tasks (RIGHT goals)? How does the answer depend on:
- how far the target is from pretraining: in distribution, out of distribution, or a noisier sim;
- the context arm;
- the amount of target data?

How close does adaptation get to a specialist trained from scratch in the target environment?

## 1. Redefine Box A into ID and OOD sets

In box coordinates u ∈ [−1, 1]¹⁰ (lo → −1, hi → +1):

- **ID:** |u| ≤ 0.6 on every parameter, i.e. the central 60 % of each range.
- **OOD:** 0.6 < |u| ≤ 1 on at least one parameter, i.e. the outer 20 % at each end.

| parameter | Box A | ID (central 60 %) | OOD bands (outer 20 % each end) |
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

**Feasibility in the clean sim holds by construction.** All 1024 corners of Box A pass both physics probes
(paddle mobility ≥ 17.7 cm, puck reach OK), and the probes are monotone in each parameter, so every point of Box A
passes. Both ID and OOD lie inside Box A.

## 2. Pretraining (5 seeds × 4 arms)

- **Runs:** CRL (jg0, all4 learner settings, `matmul_precision: high`) with domain randomization over the ID set on the
  clean sim. Arms: baseline, h → critic, h → actor + critic, oracle → actor + critic. Seeds 0–4. 20 runs.
- **Pretraining is done once.** These 20 policies are the starting point for all three adaptation settings; there is
  no separate pretraining for S2.
- **Held-out ID validation environments** (best-checkpoint selection) are drawn inside the ID set and excluded from
  training, as `DRSpace` does now. They are disjoint from the S1-ID target environments.
- **Early stopping** as in Box A: min 16M steps, patience 12M.
- **Saved per run:**
  - the best checkpoint (selected on ID validation) and the final checkpoint, each with its context encoder. No
    intermediate checkpoints: turn `checkpoint_every_rounds` off.
  - the warm replay buffer, built as in `runs/crl/adapt_11_2_warm2` but from the **final** checkpoint (the one that
    is adapted): 1M steps of the frozen final policy over its training environments, sanity-checked against that
    checkpoint's pretraining validation score.

## 3. Adaptation settings

| setting | target environments (5, fixed in a JSON) | sim |
|---|---|---|
| **S1-ID** | ID points not used in pretraining (not training, not validation) | clean |
| **S1-OOD** | OOD points, graded by k = number of parameters in an edge band (e.g. 2 / 2 / 1 at k = 1 / 3 / 10) | clean |
| **S2** | ID points not used in pretraining | noisy |

- **Clean sim** = `configs/new_juggle/sysid_v2_hist4_realplant.yaml` with `hist_len: 1`, `puck_noise: false`,
  `action_latency: 0`.
- **Noisy sim** = the same base with the three sim settings turned back on: `hist_len: 4` (action smoothing),
  `action_latency: 2`, `puck_noise: true`. The fourth all4 change (batch 2048) is a learner setting and stays.
- **Starting point:** the **final** pretraining checkpoint, not the best. The best checkpoint is selected on validation,
  so adapting it would build in a selection bias. 11.2 / 11.3 adapted the best checkpoint.
- **Update rule:** the 11.2 full update (append_target): all networks trained, starting from the final checkpoint and
  its warm buffer, target transitions appended to a **FIFO** replay of 1M.
  - The warm buffer is only there so adaptation starts from the checkpoint's performance instead of first losing it
    ([2026-12-01_02-40](2026-12-01_02-40_crl-11-2-warm-replay-ablations.md),
    [2026-12-02_22-46](2026-12-02_22-46_crl-11-2-saved-warm-buffer-redo.md)).
  - Beyond 1M target steps the replay holds target data only. That is intended.
- **Goals:** adapt on the 15 LEFT lattice goals; the 15 RIGHT goals are held out. hit10 = puck within 10 cm.
- **Reported per (run, target):** source, before, adapted at each milestone, and the specialist ceiling (every target has
  one). No matched no-target control.

## 4. Train / test curves (separate figures for pretraining and adaptation)

Every point is a fresh evaluation rollout with the deterministic policy, never transitions used for training.
Evaluation seeds are disjoint from collection seeds and identical across arms and runs.

**Test environments depend on the setting:**

| setting | test environments | sim |
|---|---|---|
| S1-ID | the S1-ID target environments (held-out ID points) | clean |
| S1-OOD | the S1-OOD target environments (OOD points) | clean |
| S2 | the S2 target environments (held-out ID points) | noisy |

**Pretraining figure (one per setting; x = pretraining steps).** Pretraining is shared, so each periodic evaluation
runs all three test sets, and each setting's figure shows its own test curve.

| curve | environments | goals |
|---|---|---|
| train | environments sampled from the ID training distribution, clean sim | all 35 lattice goals |
| test | the setting's test environments (table above) | all 35 lattice goals |

**Adaptation figure (one per setting; x = target steps, log scale).**

| curve | environments | goals | what it measures |
|---|---|---|---|
| train | the target environment | LEFT (adapted on) | fit to the fine-tuning tasks |
| test | the target environment | RIGHT (held out) | the hypothesis |
| source | held-out ID validation environments, clean sim | all 35 | forgetting; the only check on drift without a no-target control |

## 5. Data-scaling study (on hold: scope being reconsidered)

- **Starts from** the 5-seed pretrained policies (final checkpoint) with their warm buffers.
- **Grid:** 3 settings × 4 arms × 5 seeds × 5 targets = 300 adaptation runs.
- **One adaptation run per (setting, arm, seed, target) to 2M target steps.** Milestones are 20k / 200k / 2M (20M
  dropped for now). Each milestone is a prefix of the same run, so milestones add no extra runs, as long as no schedule
  depends on the total budget.
- **Evaluated** periodically (log-spaced, for the curves) and at every milestone.
- **Checkpoints per milestone window** (0–20k, 20k–200k, 200k–2M):
  - **latest**: the state exactly at the milestone;
  - **best**: the best evaluation on the train curve (target LEFT goals) within that window.

  That's 6 checkpoints per run, kept for later analysis. The final (2M) checkpoint is the last window's latest.
- **Headline numbers use the latest checkpoint at each milestone** (no selection). The best-in-window checkpoints are
  for analysis.
- **Update-to-data ratio 0.1** (11.2: 2000 updates per 20k steps), so 2M target steps is 200k updates per run, 100×
  an 11.3 adaptation.
- **Not included now:** residual / freezing variants (later).
- **Estimate** (from 11.3: ~16 updates/s per A5500 including eval and collection; ±50 %):

  | window | updates (all 300 runs) | 4 GPUs | 5 GPUs |
  |---|---|---|---|
  | 0 → 20k | 0.6M | ~2.5 h | ~2 h |
  | 20k → 200k | 5.4M | ~23 h | ~19 h |
  | 200k → 2M | 54M | ~9.5 days | ~7.5 days |
  | **total** | 60M | **~10.5 days** | **~8.5 days** |

  90 % of the time is the 200k → 2M window. A lower update rate past 200k (e.g. pretraining's 0.004) would bring it to
  ~1.5 days but changes the recipe.
- **Storage:** 300 runs × 6 checkpoints ≈ 680 GB with full checkpoints (379 MB), ~230 GB parameters only, ~115 GB
  parameters only in 16-bit. More than the space left after round 1 (see below).

## 6. Ceiling: per-target specialists

- **Runs:** CRL trained from scratch in one target environment (that environment only, its sim). Specialists cover
  **all 5 targets per setting**, 15 in total, 1 seed each.
- **Logged:** train / test curves.
- **Stopping, by a plateau rule with a renewing window:**
  - minimum 4M steps;
  - then stop once train hit10 has not improved by more than 1 point for 4M steps;
  - every improvement of more than 1 point restarts the 4M patience window.
- **Saved:** best and final checkpoints only.
- **Reported:** LEFT and RIGHT hit10 per target, plus the specialist's learning curve on the same step axis as
  adaptation.

## Decided (2026-12-09 review)

- **Targets:** 5 per setting (S1-ID, S1-OOD, S2), 15 in total.
- **Plateau rule for specialists:** minimum 4M steps, then 4M patience at a 1-point threshold; each improvement
  restarts the window.
- **Specialists:** one per target (15), 1 seed each.
- **Adapted checkpoint:** the final pretraining checkpoint (no best-checkpoint selection bias). The warm buffer is
  built from it.
- **Adaptation milestones:** 20k / 200k / 2M (no 20M for now). Best and latest checkpoint per milestone window; best
  selected on the train curve (target LEFT goals).
- **Replay:** FIFO through the whole adaptation; target-only past 1M steps is intended.
- **Storage location:** all data, runs, buffers and envs under `/datastor2/rohanp` (via the repo symlinks `runs`,
  `data`, `results`, `.venv-jax`); nothing in `/u/rohanp` (10 GB quota, full).

## Round 1 (current scope): pretraining, warm buffer fills, specialists

Adaptation (section 5) is on hold. Round 1 builds everything adaptation will start from, plus the ceilings.

**Work before launching** (implementation and smoke tests, a few hours):
1. **Partition and targets:**
   - encode the ID / OOD partition (central 60 % / outer 20 % bands);
   - re-check Box A feasibility in the noisy sim;
   - draw the 5 targets per setting (OOD graded by k).
2. **Pretraining config:**
   - domain randomization over the ID set;
   - train curve plus one test curve per setting (section 4);
   - best + final checkpoints only.
3. **Warm buffer fill** from the final checkpoint.
4. **Specialist runner:**
   - the renewing plateau rule;
   - train / test curves;
   - best + final checkpoints;
   - noisy sim for the S2 targets.
5. **Smoke tests,** then check the GPUs are idle (~4 MiB, 0 %) and launch.

**Time** (scaled from Box A: 12 runs in 2.7 h on lovelace, adjusted for the midi A5500s):

| stage | runs | 4 GPUs | 5 GPUs |
|---|---|---|---|
| pretraining (5 seeds × 4 arms, early stopping, ~16–24M steps) | 20 | ~6–10 h | ~5–8 h |
| warm buffer fills (1M steps from each final checkpoint, plus sanity check) | 20 | ~1–2 h | ~1–2 h |
| specialists (plateau rule, ~8–12M steps each) | 15 | ~3–5 h | ~2–4 h |
| **total, specialists alongside pretraining** | | **~9–14 h** | **~7–11 h** |
| total, everything one after another | | ~10–17 h | ~8–14 h |

- The specialists don't depend on pretraining (only on the target lists and the noisy-sim re-check), so they can share
  the GPUs with it.
- **Risks to the estimate:**
  - the per-setting test evaluations during pretraining (3 sets × 5 targets, one in the noisy sim) add maybe 10–20 %;
  - S2 specialists may run past 12M: CRL from scratch in the noisy sim learned slowly before.

**Storage:**

| what | size |
|---|---|
| pretraining: 20 × (best + final checkpoint at 379 MB, warm buffer ~163 MB, logs) | ~19 GB |
| specialists: 15 × (best + final checkpoint) | ~11 GB |
| **total** | **~30 GB** of the 110 GB free on `/datastor2` (2026-12-09) |

This leaves ~80 GB for adaptation.

## Open for adaptation (not needed for round 1)

1. **Storage:** the adaptation checkpoints (~115–680 GB) exceed the space left after round 1. Options:
   - parameters only in 16-bit;
   - free the 38 GB `/datastor2/rohanp/air_hockey_crl_backup_2026-12-07.zip` (duplicates the unzipped directory next
     to it; only with your OK);
   - more space.
2. **Update rate past 200k:** keep 0.1 (~9–11 days) or lower it (~1.5 days, changes the recipe).

## Reminders

- **Re-check Box A feasibility in the noisy sim before drawing S2 targets.** Smoothing and latency slow the paddle,
  and paddle mobility is what defined Box A. The probes (`scripts/goal_conditioned_rl/dr_feasibility.py`) ran on the
  clean sim (hist_len 1, latency 0, occlusions off) and need a sim-override switch. S2 targets are ID points, which
  are further from the infeasible corners, but this is still unverified.
- **The oracle arm sees the true physics parameters but not the noise switches,** so it is not a perfect oracle in S2.
- **Dropping the no-target control** means adapted − before mixes the target effect with update drift (11.2's
  control drifted ~−5 points). The source curve is the remaining check.
- **Not started:** waiting for the go-ahead on round 1.
- **Pretraining best checkpoints came at 4–12M steps while runs continued to 16–24M,** so the final checkpoint may
  score below the best. Report both at pretraining, and adapt the final.
- **Placement and storage:** only fully idle GPUs (~4 MiB used, 0 % utilisation); all runs, buffers and envs under
  `/datastor2/rohanp`.
