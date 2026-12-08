# Spec 11.2 over 50 in-distribution targets: adapting on the LEFT goals (append_target) vs a matched no-target control

- **Date**: 2026-12-03 08:39 UTC start (02:39 CST; host lovelace, 4× Quadro RTX 6000)
- **Status**: done (all 12 runs × 50 targets finished 18:19 CST, 2026-12-03)
- **Follows**: [2026-12-02_22-46](2026-12-02_22-46_crl-11-2-saved-warm-buffer-redo.md) (saved, validated warm buffers;
  the 4-target redo that motivated this run)
- **Run dirs**: `runs/crl/adapt_11_2_many/` (`targets_id50.json`, `<arm>_s<seed>/{results.json,adapt.log,stdout.log}`,
  `summary.md`, `plots/effect_scatter.png`, `launcher.log`); smoke test `runs/crl/adapt_11_2_many_smoke/`
- **Code**:
  - `scripts/goal_conditioned_rl/make_11_2_targets.py` (target set)
  - `scripts/goal_conditioned_rl/adapt_warm_jg0_dr.py`, new flags `--all-targets`, `--matched-control`,
    `--final-eval-only`
  - `scripts/goal_conditioned_rl/run_adapt_11_2_many.sh` (launcher, retries a crashed run up to 3 times; resumes per
    target and condition)
  - `scripts/goal_conditioned_rl/summarize_adapt_11_2_many.py` (tables + scatter)

## Question
Hypothesis under test: for a CRL policy trained with domain randomization, parameter updates on a 20k-sample budget in
a sampled target domain, commanded only at the LEFT goals, improve the LEFT goals but give the same or worse
performance on the held-out RIGHT goals. Supporting it would back the claim that parameter updates to a DR-trained
CRL policy do not help it adapt on goals (tasks) it was not adapted on.

The 4-target run ([2026-12-02_22-46](2026-12-02_22-46_crl-11-2-saved-warm-buffer-redo.md)) showed the effect is
small and that raw before/after numbers are confounded by drift that happens with no target data at all. This run
scales the number of target domains from 4 to 50 and gives every target its own no-target control.

## Setup
- **Policies and buffers:** the box-A best checkpoints, 4 arms × 3 seeds (`runs/crl/jg0_drfeas/<arm>_s<seed>`), each
  started from its saved, validated warm buffer (`runs/crl/adapt_11_2_warm2/<arm>_s<seed>/warm_replay.npz`).
- **Targets:** 50 in-distribution environments (`runs/crl/adapt_11_2_many/targets_id50.json`).
  - They are drawn with pretraining's own training sampler (`DRSpace.sample_train`, seed 20261203): uniform in box A,
    rejecting the held-out test/val neighbourhoods. Every target lies where the DR policies were trained.
  - Checked: max |u| = 1.000 (inside the box); min distance to a held-out set 1.139 > r_excl 1.133; paddle_damping
    12.76–14.95.
  - The same 50 targets are used by every arm and seed.
  - Out-of-distribution targets were dropped for this run (user decision).
- **Per (arm, seed, target)**, each from the same checkpoint and warm buffer:
  - **before:** evaluate in the target sim.
  - **adapted** (`append_target`): 20k target-sim steps commanded at the LEFT goals only (10 lanes × 2000 steps, one
    100-step pre-roll per lane), rows appended to the warm FIFO replay, uniform sampling (~1.2 % of the drawn rows
    are target rows), 2000 updates (batch 2048, Adam state continued, encoder trained). Then evaluate.
  - **matched control** (`append_dr`): 20k box-A DR steps with uniform goals, new parameters every 1000 steps, 2000
    updates, with its own seed for every target (`1000·condition + target index`). It never sees the target. Then
    evaluate on that target.
- **Eval:** in the target sim, 15 LEFT + 15 RIGHT lattice goals × 10 launches = 150 episodes per side. Launch and
  pre-roll seeds are paired across before / adapted / control. Evaluation is done only before and after the full
  budget (no per-chunk evals).
- **hit10** = % of eval episodes (one goal × one launch, 600 steps) in which the puck comes within 10 cm of the
  commanded goal.
- **Scale:** 12 runs × 50 targets × 2 adaptations = 1,200 adaptations; 12 processes, 3 per GPU, 5 env workers each.
  Measured cost from the 4-target run is ~328 s per adaptation and ~24 s per 300-episode eval, so the expected
  duration is about 10 h.

## Reporting (agreed before running)
Per arm: each seed's numbers are averaged over the 50 targets, then mean ± std err over the 3 seeds (seeds are the
unit). Also pooled over all 4 arms (12 runs).
1. **Raw hit10 (%)**: before left / right; adapted left / right; control left / right.
2. **Δ = after − before**: adapted Δ left / Δ right; control Δ left / Δ right.
3. **Adapted − control**: left and right, each with a t 95 % interval over seeds, plus the number of seeds (of 3)
   and targets (of 50) where it is positive.

Limits to state with the results: there are no specialists for these targets (no ceiling); conclusions about
DR-trained CRL rest on 3 pretraining seeds per arm.

## Run log
- 03:00 CST: launched all 12 runs (`launcher.log`); smoke test before that (2 runs × 2 targets) passed, and the
  summary matched a hand recomputation from `results.json`.
- 03:22 CST: `ctx_critic_s0` aborted (exit 134) while compiling its first adaptation. The cause is XLA's GEMM
  autotuner correctness check (`buffer_comparator.cc:165 Check failed: Host comparison succeeded even though GPU
  comparison failed`, after "Results mismatch between different GEMM algorithms"). The same run had logged 139 of these
  autotuner warnings in the warm2 stage 2 without crashing.
  - All 50 "before" evals were already saved.
  - The automatic retry was replaced by a dedicated launcher with `XLA_FLAGS=--xla_gpu_autotune_level=2`
    (`launcher_ctx_critic_s0.log`). This keeps autotuning but skips the cross-check, so it can only change which
    GEMM algorithm is used (speed and last-bit rounding), not the recipe.
  - The other 11 runs use the default autotuner.
- 03:43 CST: the first target finished in all 12 runs. Measured cost per adaptation under full load is 7–10 min,
  not the 5.5 min estimated from the warm2 run. Training is now GPU-bound almost continuously at 3 runs per GPU
  (100 % util, 90–127 s per 500 updates vs 78 s before, when the per-chunk evals interleaved).
  - Per target: ~15 min for baseline / oracle, ~18–19 min for the encoder arms.
  - Revised finish: ~16:00 CST for baseline / oracle and ~19:30 CST for the encoder arms (~16.5 h in total).
  - The round-robin puts all three runs of an arm on one GPU (GPU 3 holds the three h → actor + critic runs), so it
    is the last to finish.
- 13:30 CST: interim results on targets id000–id033 (finished in all 12 runs):
  [2026-12-03_19-45](2026-12-03_19-45_crl-11-2-many-targets-interim-34.md). Revised finish ~18:45 CST.
- 18:19 CST: all runs finished (one crash total, ctx_critic_s0 at 03:22, handled above). ~15.3 h.
- 16:35 CST: source-sim reference (each run's pretrained policy on 34 of its own training environments, GPUs 0/1
  after baseline / oracle finished): in the same interim note, `runs/crl/adapt_11_2_many/source_train_envs/`.

## Results
All 50 targets, all 12 runs. Per run: mean over targets; mean ± std err over 3 seeds per arm; t 95 % CI over seeds.
Full tables: `runs/crl/adapt_11_2_many/summary.md`; charts `runs/crl/adapt_11_2_many/plots/{raw_hit10,delta,
adapted_minus_control,effect_scatter}.png`; source reference `runs/crl/adapt_11_2_many/source_train_envs/{summary.md,
plots/source_vs_target.png}` (34 training environments per run; see the interim note for how they were chosen).

**Oracle → actor + critic is a privileged reference, not a deployable method:** it is given the target's true
physics parameters as input during adaptation and evaluation (decided after the run). The primary pooled row is the
9 deployable runs (baseline, h → critic, h → actor + critic); the 12-run row is kept for continuity with the interim
note.

### 1. Raw hit10 (%)

| arm | source (trained envs): left / right | before: left / right | adapted: left / right | control: left / right |
|---|---|---|---|---|
| baseline (no context) | 83.0 ± 4.2 / 87.9 ± 2.6 | 80.8 ± 3.4 / 85.0 ± 1.9 | 80.4 ± 2.8 / 79.1 ± 2.3 | 79.3 ± 3.4 / 79.9 ± 1.8 |
| h → critic | 86.4 ± 0.9 / 84.8 ± 1.8 | 84.2 ± 0.7 / 82.4 ± 2.6 | 80.6 ± 1.1 / 75.7 ± 3.2 | 78.7 ± 1.6 / 76.8 ± 2.8 |
| h → actor + critic | 78.6 ± 1.9 / 76.9 ± 6.5 | 77.8 ± 0.3 / 76.4 ± 5.2 | 74.6 ± 1.4 / 70.8 ± 4.5 | 70.9 ± 2.5 / 73.0 ± 4.4 |
| **deployable pooled (9 runs)** | 82.7 ± 1.7 / 83.2 ± 2.6 | 81.0 ± 1.4 / 81.2 ± 2.2 | 78.5 ± 1.4 / 75.2 ± 2.1 | 76.3 ± 1.9 / 76.6 ± 1.9 |
| oracle → actor + critic (privileged) | 79.7 ± 2.7 / 78.0 ± 0.9 | 80.0 ± 2.0 / 76.7 ± 1.0 | 76.4 ± 5.2 / 74.7 ± 4.8 | 68.2 ± 7.7 / 70.2 ± 6.9 |
| all arms (12 runs) | 82.0 ± 1.5 / 81.9 ± 2.1 | 80.7 ± 1.1 / 80.1 ± 1.7 | 78.0 ± 1.5 / 75.1 ± 1.9 | 74.3 ± 2.4 / 75.0 ± 2.2 |

### 2. Δ = after − before (hit10 points)

| arm | adapted: Δ left / Δ right | control: Δ left / Δ right |
|---|---|---|
| baseline (no context) | −0.4 ± 6.1 / −5.8 ± 0.5 | −1.6 ± 6.8 / −5.1 ± 0.9 |
| h → critic | −3.6 ± 1.8 / −6.6 ± 1.6 | −5.5 ± 2.2 / −5.5 ± 2.2 |
| h → actor + critic | −3.2 ± 1.5 / −5.5 ± 8.8 | −7.0 ± 2.5 / −3.4 ± 8.3 |
| **deployable pooled (9)** | −2.4 ± 2.0 [−6.9, +2.1] / −6.0 ± 2.6 [−12.0, 0.0] | −4.7 ± 2.3 [−10.1, +0.7] / −4.7 ± 2.5 [−10.5, +1.2] |
| oracle (privileged) | −3.6 ± 7.1 / −2.0 ± 4.5 | −11.7 ± 9.7 / −6.5 ± 6.1 |
| all arms (12) | −2.7 ± 2.1 / −5.0 ± 2.2 | −6.5 ± 2.8 / −5.1 ± 2.3 |

### 3. Adapted − control (hit10 points)

| arm | left: mean ± se | left 95 % CI | seeds > 0 | targets > 0 | right: mean ± se | right 95 % CI | seeds > 0 | targets > 0 |
|---|---|---|---|---|---|---|---|---|
| baseline (no context) | +1.1 ± 0.8 | [−2.5, +4.7] | 2 / 3 | 29 / 50 | −0.8 ± 1.3 | [−6.2, +4.6] | 1 / 3 | 24 / 50 |
| h → critic | +1.9 ± 0.5 | [−0.2, +4.1] | 3 / 3 | 38 / 50 | −1.1 ± 1.0 | [−5.4, +3.2] | 1 / 3 | 19 / 50 |
| h → actor + critic | +3.8 ± 1.1 | [−1.0, +8.5] | 3 / 3 | 39 / 50 | −2.2 ± 0.7 | [−5.0, +0.6] | 0 / 3 | 20 / 50 |
| **deployable pooled (9)** | **+2.3 ± 0.6** | **[+0.9, +3.6]** | 8 / 9 | 42 / 50 | **−1.3 ± 0.5** | **[−2.6, −0.1]** | 2 / 9 | 16 / 50 |
| oracle (privileged) | +8.1 ± 2.6 | [−3.2, +19.4] | 3 / 3 | 46 / 50 | +4.5 ± 2.9 | [−8.1, +17.1] | 2 / 3 | 39 / 50 |
| all arms (12) | +3.7 ± 1.0 | [+1.4, +6.0] | 11 / 12 | 44 / 50 | +0.1 ± 1.1 | [−2.2, +2.5] | 4 / 12 | 28 / 50 |

### 4. Gap to source (target − source, paired by seed)

| | before − source | adapted − source |
|---|---|---|
| deployable pooled (9), left | −1.7 ± 0.8 [−3.6, +0.1], 7 / 9 below | −4.2 ± 2.1 [−8.9, +0.6], 8 / 9 below |
| deployable pooled (9), right | −2.0 ± 0.8 [−3.7, −0.2], 7 / 9 below | −8.0 ± 2.9 [−14.8, −1.2], 8 / 9 below |
| all arms (12), left | −1.2 ± 0.7 [−2.7, +0.2] | −4.0 ± 2.3 [−8.9, +1.0] |
| all arms (12), right | −1.8 ± 0.6 [−3.2, −0.5] | −6.8 ± 2.5 [−12.4, −1.2] |

With all 50 targets the before − source gap is smaller than on the first 34 (deployable −3.4 / −3.5 there): the last
16 targets happened to be easier, so the gap is ~2 points and only marginally significant.

## Conclusion
- **The hypothesis holds for the deployable arms.** Relative to a matched no-target control, 20k target-sim steps
  commanded at the LEFT goals improve the LEFT goals by +2.3 points (CI [+0.9, +3.6]; 8 / 9 seeds, 42 / 50 targets)
  and make the held-out RIGHT goals slightly worse, −1.3 points (CI [−2.6, −0.1]; 2 / 9 seeds, 16 / 50 targets
  positive). Per arm the left gain grows with how much the policy can use context (baseline +1.1, h → critic +1.9,
  h → actor + critic +3.8), and so does the right loss (−0.8, −1.1, −2.2); no single arm's interval excludes 0 with
  3 seeds.
- **The effect is small and does not recover source performance.** All conditions drift down during the 2000
  updates (control −4.7 / −4.7 pooled). Adapted ends 4.2 (left) and 8.0 (right) points below the source reference,
  further below than before adaptation (−1.7 / −2.0). The target data offsets part of the drift on the trained-on
  goals only.
- **Before adaptation, new in-distribution targets are only ~2 points below source**, so for in-distribution targets
  there was little to recover in the first place.
- **The privileged oracle arm behaves differently:** it gains on both sides (+8.1 / +4.5) with large seed spread.
  With the true parameters as input, one update may carry across goals; this is not available to a deployable method.
- Limits: 3 pretraining seeds per arm; no per-target specialist ceiling; targets are in-distribution draws from the
  trained region (nearest training environment 0.36–1.23, median ~0.8, vs ≥ 1.13 for the held-out sets). Held-out
  `test_id` targets are the natural next run.
