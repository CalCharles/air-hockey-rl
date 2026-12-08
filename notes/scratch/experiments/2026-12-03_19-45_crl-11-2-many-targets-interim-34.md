# Spec 11.2, many targets: interim results on the first 34 of 50 targets (all 12 runs)

- **Date**: 2026-12-03 19:45 UTC (13:45 CST), while the run was still going
- **Status**: interim. The final results for all 50 targets go in the main note,
  [2026-12-03_08-39](2026-12-03_08-39_crl-11-2-many-targets-matched-control.md); setup, controls and the reporting
  plan are defined there.
- **Data**: snapshot of `runs/crl/adapt_11_2_many/*/results.json` at 13:30 CST, filtered to targets id000–id033
  -> `runs/crl/adapt_11_2_many/interim_34/` (`summary.md`, `plots/effect_scatter.png`)

## What is included
- Targets id000–id033: the 34 of the 50 in-distribution targets that are finished in **all 12 runs** (4 arms × 3
  seeds). Every arm and seed is averaged over the same 34 targets.
- A (run, target) pair counts only if before, adapted (append_target) and matched control (append_dr) all exist.
  Both adapted and control are the final eval after all 2000 updates (`updates_done = 2000`, checked for every
  entry). Nothing from a condition that was still training is included.
- Targets id034–id049 are left out here, even where some runs had finished them (up to id040).

## Definitions
- **hit10**: % of eval episodes (one goal × one launch, 600 steps) in which the puck comes within 10 cm of the goal.
  LEFT = the 15 goals the adaptation was commanded at; RIGHT = the 15 held-out goals. 10 launches per goal, so 150
  episodes per side per eval.
- **adapted**: 20k target-sim steps on the LEFT goals appended to the warm buffer, then 2000 updates.
  **control**: 20k box-A DR steps (never sees the target), then 2000 updates, with its own seed per target.
- **Aggregation:** each seed is averaged over the 34 targets. Arms report mean ± std err over 3 seeds; "all arms" is
  over the 12 runs. 95 % CI: t interval over seeds.

## 1. Raw hit10 (%)

| arm | before: left / right | adapted: left / right | control: left / right |
|---|---|---|---|
| baseline (no context) | 79.0 ± 3.7 / 83.3 ± 2.4 | 78.7 ± 2.9 / 77.2 ± 2.2 | 76.7 ± 3.3 / 78.1 ± 1.8 |
| h → critic | 82.6 ± 1.0 / 80.8 ± 2.8 | 78.8 ± 1.2 / 74.2 ± 3.2 | 77.1 ± 1.7 / 74.6 ± 3.0 |
| h → actor + critic | 76.3 ± 0.6 / 74.9 ± 5.6 | 73.0 ± 1.3 / 69.0 ± 4.7 | 70.6 ± 2.4 / 72.3 ± 4.5 |
| oracle → actor + critic | 79.1 ± 2.1 / 75.5 ± 0.9 | 75.7 ± 5.9 / 73.8 ± 5.0 | 67.7 ± 7.4 / 69.0 ± 7.3 |
| all arms (12 runs) | 79.2 ± 1.2 / 78.6 ± 1.8 | 76.6 ± 1.6 / 73.5 ± 1.9 | 73.0 ± 2.2 / 73.5 ± 2.2 |

## 2. Δ = after − before (hit10 points)

| arm | adapted: Δ left / Δ right | control: Δ left / Δ right |
|---|---|---|
| baseline (no context) | −0.3 ± 6.6 / −6.1 ± 0.6 | −2.3 ± 7.0 / −5.2 ± 1.0 |
| h → critic | −3.7 ± 2.1 / −6.6 ± 1.4 | −5.5 ± 2.6 / −6.2 ± 2.5 |
| h → actor + critic | −3.3 ± 1.2 / −5.9 ± 9.4 | −5.6 ± 2.3 / −2.6 ± 9.0 |
| oracle → actor + critic | −3.4 ± 8.0 / −1.8 ± 4.5 | −11.4 ± 9.6 / −6.6 ± 6.5 |
| all arms (12 runs) | −2.7 ± 2.3 / −5.1 ± 2.3 | −6.2 ± 2.8 / −5.1 ± 2.5 |

### 2b. Is the before → after change significant? (95 % CI of Δ over seeds; seeds with Δ < 0)

| arm | adapted Δ left | adapted Δ right | control Δ left | control Δ right |
|---|---|---|---|---|
| baseline (no context) | [−28.5, +28.0], 2 / 3 | **[−8.5, −3.7], 3 / 3** | [−32.6, +28.0], 2 / 3 | **[−9.6, −0.7], 3 / 3** |
| h → critic | [−13.0, +5.5], 2 / 3 | **[−12.8, −0.4], 3 / 3** | [−16.8, +5.8], 3 / 3 | [−16.9, +4.4], 3 / 3 |
| h → actor + critic | [−8.7, +2.1], 3 / 3 | [−46.4, +34.5], 1 / 3 | [−15.4, +4.1], 3 / 3 | [−41.3, +36.1], 1 / 3 |
| oracle → actor + critic | [−37.9, +31.2], 1 / 3 | [−21.0, +17.5], 2 / 3 | [−52.6, +29.7], 2 / 3 | [−34.5, +21.3], 2 / 3 |
| all arms (12 runs) | [−7.8, +2.4], 8 / 12 | [−10.2, 0.0], 9 / 12 | [−12.4, 0.0], 10 / 12 | [−10.6, +0.3], 9 / 12 |

Bold: the interval excludes 0. "0.0" means the bound rounds to zero (borderline).

- **Mostly not significant per arm.** With 3 seeds (t = 4.30) and seeds that differ a lot in how much they drift,
  most per-arm before → after intervals are tens of points wide. Only the baseline's RIGHT drop (adapted and
  control) and h → critic's adapted RIGHT drop exclude 0.
- **Pooled:** the RIGHT goals drop ~5 points under both conditions, and the control's LEFT drop (−6.2) is borderline:
  each interval just reaches 0. The adapted LEFT change (−2.7, [−7.8, +2.4]) is not distinguishable from 0.
- The seed-to-seed spread in Δ is much larger than in adapted − control (section 3), because drift varies by seed
  while adapted and control share a seed's drift. That is why the paired difference in section 3 is the sharper
  test.

### Figures (per arm; bars: mean over seeds; error bars: ± std err over seeds)
- Raw hit10, before vs adapted, LEFT and RIGHT, with dashed lines carrying each bar's ± std err ends across to its
  neighbour: `runs/crl/adapt_11_2_many/interim_34/plots/raw_hit10.png`. Overlap of std err bars is only a visual
  guide: a non-overlap is not a test, and before / adapted are paired by seed (the 2b intervals are the test).
- Δ = after − before: `runs/crl/adapt_11_2_many/interim_34/plots/delta.png`
- Adapted − control: `runs/crl/adapt_11_2_many/interim_34/plots/adapted_minus_control.png`

Made with `scripts/goal_conditioned_rl/plot_adapt_11_2_many.py --root runs/crl/adapt_11_2_many/interim_34`.

## 3. Adapted − control (hit10 points, after adaptation)
Seeds > 0: seeds whose 34-target mean difference is positive. Targets > 0: targets whose difference, averaged over
the group's runs, is positive.

| arm | left: mean ± se | left 95 % CI | left seeds > 0 | left targets > 0 | right: mean ± se | right 95 % CI | right seeds > 0 | right targets > 0 |
|---|---|---|---|---|---|---|---|---|
| baseline (no context) | +2.0 ± 0.8 | [−1.5, +5.6] | 3 / 3 | 22 / 34 | −0.9 ± 1.3 | [−6.7, +4.9] | 1 / 3 | 17 / 34 |
| h → critic | +1.7 ± 0.5 | [−0.3, +3.8] | 3 / 3 | 25 / 34 | −0.4 ± 1.3 | [−6.1, +5.4] | 1 / 3 | 15 / 34 |
| h → actor + critic | +2.4 ± 1.1 | [−2.3, +7.0] | 3 / 3 | 23 / 34 | −3.3 ± 0.5 | [−5.4, −1.2] | 0 / 3 | 11 / 34 |
| oracle → actor + critic | +8.1 ± 2.5 | [−2.9, +19.0] | 3 / 3 | 31 / 34 | +4.8 ± 3.6 | [−10.8, +20.4] | 2 / 3 | 27 / 34 |
| all arms (12 runs) | **+3.5 ± 1.0** | **[+1.3, +5.8]** | **12 / 12** | 29 / 34 | **+0.1 ± 1.3** | **[−2.7, +2.8]** | 4 / 12 | 19 / 34 |

Per-target scatter (left effect vs right effect, mean over seeds, per arm):
`runs/crl/adapt_11_2_many/interim_34/plots/effect_scatter.png`.

## Reading (interim)
- **So far the pattern matches the hypothesis.** Compared with the matched no-target control, adapting on the LEFT
  goals helps the LEFT goals: pooled +3.5 points, the interval excludes 0, and all 12 seeds are positive. It does
  nothing for the held-out RIGHT goals: pooled +0.1, interval [−2.7, +2.8], 4 of 12 seeds positive.
- **Per arm (no context, h → critic, h → actor + critic):** the left effect is small (+1.7 to +2.4) and positive in
  all 3 seeds, but no single arm's interval excludes 0 with n = 3. The right effect is ≤ 0. For h → actor + critic it
  is negative with an interval that excludes 0 (−3.3, [−5.4, −1.2]; 0 of 3 seeds positive).
- **Oracle → actor + critic is the exception:** larger gains on both sides (+8.1 left, +4.8 right; 31 / 34 and
  27 / 34 targets positive). Its seed spread is large, so neither interval excludes 0. A possible reason (not tested)
  is that true physics parameters as context let one update carry across goals.
- **Both conditions lose ground against "before":** the pooled control drops −6.2 left / −5.1 right; adapted drops
  −2.7 / −5.1. Adaptation does not raise the LEFT goals above the starting policy, it loses less than the
  no-target control does. That drift is why adapted − control is the measure, not after − before (same drift as in
  [2026-12-02_22-46](2026-12-02_22-46_crl-11-2-saved-warm-buffer-redo.md)).

## Limits
- 34 of 50 targets. The remaining 16 can still move the numbers.
- 3 pretraining seeds per arm, so the per-arm intervals are wide.
- No specialist (ceiling) per target.

## Source-sim reference: the same policies on environments they trained on (added 16:35 CST)
Question: how far below source-sim performance are the targets, before and after adaptation?

- **Source environments.** `train_jg0_dr` draws each round's 500 lane environments with
  `DRSpace.sample_train(default_rng([seed, 31]), 500)`, so they can be regenerated exactly. The `best_policy` checkpoint
  used here was saved after round 8–28 depending on the run, so it had trained on rounds 1..best (4,000–14,000
  environments). For each run, 34 of those were drawn uniformly
  (`scripts/goal_conditioned_rl/make_11_2_train_envs.py`, `runs/crl/adapt_11_2_many/source_train_envs/*_envs.json`).
- **Eval:** identical to "before" (pretrained policy, 15 LEFT + 15 RIGHT goals × 10 launches, same seeds), run with
  `adapt_warm_jg0_dr.py --eval-only` on the idle GPUs 0/1 (`source_train_envs/run_source_eval.sh`).
  - Check: target id000 re-evaluated in every run reproduces its "before" exactly in 8 of 12 runs, within 0.7 points in
    3, and 3.3 points in ctx_actor_critic_s0 (run-to-run GEMM algorithm choice).
  - A CPU-only eval was tried first. It was 4× slower per eval (~105 s) and not bit-identical to the GPU evals, so it
    was dropped.
- **Distance check, corrected for the best-checkpoint rounds:** the 34 targets' nearest training environment is
  0.36–1.23 away (median ~0.8). The held-out sets start at 1.13, so a few targets are as far from training as a
  held-out environment.
- Summary: `runs/crl/adapt_11_2_many/source_train_envs/summary.md`; chart
  `runs/crl/adapt_11_2_many/source_train_envs/plots/source_vs_target.png` (source / target before / target
  adapted, LEFT and RIGHT, ± std err, dashed bridges). Script `scripts/goal_conditioned_rl/summarize_11_2_source.py`.

### hit10 (%), mean ± std err over 3 seeds (targets id000–id033)

| arm | source: left / right | target before: left / right | target adapted: left / right |
|---|---|---|---|
| baseline (no context) | 83.0 ± 4.2 / 87.9 ± 2.6 | 79.0 ± 3.7 / 83.3 ± 2.4 | 78.7 ± 2.9 / 77.2 ± 2.2 |
| h → critic | 86.4 ± 0.9 / 84.8 ± 1.8 | 82.6 ± 1.0 / 80.8 ± 2.8 | 78.8 ± 1.2 / 74.2 ± 3.2 |
| h → actor + critic | 78.6 ± 1.9 / 76.9 ± 6.5 | 76.3 ± 0.6 / 74.9 ± 5.6 | 73.0 ± 1.3 / 69.0 ± 4.7 |
| oracle → actor + critic | 79.7 ± 2.7 / 78.0 ± 0.9 | 79.1 ± 2.1 / 75.5 ± 0.9 | 75.7 ± 5.9 / 73.8 ± 5.0 |
| all arms (12 runs) | 82.0 ± 1.5 / 81.9 ± 2.1 | 79.2 ± 1.2 / 78.6 ± 1.8 | 76.6 ± 1.6 / 73.5 ± 1.9 |

### Gap to source (target − source, hit10 points; paired by seed; t 95 % CI; runs below source)

| | before − source | adapted − source |
|---|---|---|
| all arms, LEFT | −2.7 ± 0.7 [−4.3, −1.2], 10 / 12 | −5.4 ± 2.4 [−10.7, −0.1], 9 / 12 |
| all arms, RIGHT | −3.3 ± 0.6 [−4.7, −1.9], 11 / 12 | −8.4 ± 2.6 [−14.1, −2.6], 10 / 12 |

Per arm (3 seeds), before − source is −0.7 (oracle) to −4.0 (baseline) left and −2.0 to −4.6 right; only the
baseline's intervals exclude 0 ([−6.3, −1.7] left, [−6.0, −3.3] right). Full per-arm table in `summary.md`.

### Reading
- **There is a real, small source → target gap.** New in-distribution targets score ~3 points below the environments
  the policies trained on, on both sides (pooled intervals exclude 0; 10–11 of 12 runs below source). Unseen-but-
  in-distribution is therefore not quite equivalent to trained-on. The oracle arm shows the smallest gap (−0.7 / −2.5).
- **Adaptation does not recover it.** After append_target the targets sit further from source: −5.4 left, −8.4 right,
  because the drift seen in the control (section 2) outweighs the left-goal gain. Adapted − control (section 3)
  remains the measure of what the target data itself adds (+3.5 left, 0 right). Measured against source, it does not
  close the gap: it offsets part of the drift.
