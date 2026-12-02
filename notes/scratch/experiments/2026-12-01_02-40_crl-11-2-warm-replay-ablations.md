# Spec 11.2 redo: warm replay (half target / diluted target / no-target control / target-only) on the specialist targets, encoder trained vs frozen

Follow-up to [2026-11-30_19-25](2026-11-30_19-25_crl-11-2-parameter-space-adaptation-left-right.md), where fine-tuning on a
fresh 20k-transition target-only replay collapsed both goal sets. The question: is that collapse caused by the missing
replay? If the 1M replay is warm first, does adapting on the LEFT goals help them, and at whose expense?

## Legend: the four replay conditions
All four start from the same box-A best checkpoint and get the same 20k env steps and 2000 updates. They differ
only in what the replay buffer holds and where the 20k new steps are collected. "Warm" means the 1M replay is first
filled with box-A DR data collected by the frozen policy (the same data the policy was pretrained on).

| name in this note | code / run name | replay when adapting starts | the 20k new steps are collected in | target data in each batch |
|---|---|---|---|---|
| **target-only** | `fresh` | empty (the original 11.2 recipe) | target sim, LEFT goals | 100 % |
| **half target** | `mix` | warm 1M DR buffer + a separate target buffer | target sim, LEFT goals | 50 %, fixed (1024 of 2048) |
| **diluted target** | `append_target` | warm 1M DR buffer; target rows join the same FIFO | target sim, LEFT goals | ~2 % (uniform sampling) |
| **no-target control** | `append_dr` | warm 1M DR buffer; new rows join the same FIFO | box-A DR, uniform goals (never the target sim) | 0 % |

How to read them: the no-target control is "just keep training from the best checkpoint". Whatever diluted target
shows beyond it is the effect of the target data. Half target and target-only weight the ~19k target rows more and
more heavily.

**Answer (on this setup).**
- **The warm replay removes the collapse.** Target-only reproduces it: left −17 to −33 points, right −23 to −40. With
  diluted target the arms stay within about 6 points of their starting score on both sides.
- **No warm condition improves the adapted (left) goals.** The best is +1.1 (baseline, diluted target), which is within
  noise. The policies stay 7–30 points below the specialists on targets that the specialists solve (93–99 %).
- **Diluted target ≈ no-target control.** The control never sees the target, and it loses about as much.
  The small drift in both is just "keep training from the best checkpoint", which Phase 2 already showed degrades
  after its peak. 20k target rows are 2 % of the 1M buffer and have no measurable effect.
- **Half target is worse than diluted target and the control** on both sides: left −3 to −21, right −4 to −25. The oracle arm is worst.
- **The left-vs-right asymmetry is clear only in target-only** (baseline paired gap −17.0 ± 5.2). Under the warm conditions
  the gaps are small and change sign between arms. The no-target control shows gaps of the same size (baseline −8.2
  ± 5.1), so they are not distinguishable from noise.
- **Encoder trained vs frozen:** no consistent difference; within about 5 points everywhere.

## Setup
- **Base policies:** the Phase 2 box-A best checkpoints, 4 arms × 3 seeds (`runs/crl/jg0_drfeas/<arm>_s<seed>/best_policy`).
- **Targets:** the 4 box-A specialist environments target0–3 (`runs/crl/dr_feasibility/specialists.json`). They were
  chosen because a specialist exists for each, which shows they are feasible and gives a ceiling. Specialists
  (`runs/crl/specialists/<t>_s0`) were scored with the same eval.
- **Warm-up:** the policy and encoder are frozen; no updates. Collection is exactly as in pretraining: box-A DR,
  uniform upper-half goals, 3 rounds × 500 lanes × 1000 steps after a 100-step random pre-roll, which fills the 1M
  replay (1500 encoder instances). The same lane rule is used (`sample_actions` with lane ids 0–499).
- **Adaptation:** 20k env steps = 10 lanes × 2000 steps, in 4 chunks of 500 steps per lane.
  - Target conditions do one 100-step pre-roll per lane, so there are 19,000 CRL rows.
  - U = 2000 updates (500 after each chunk = 4 scans × 125), batch 2048, Adam state continued from the checkpoint.
  - Target conditions command LEFT goals only.
- **Conditions** (see the legend at the top):
  - half target (`mix`): each batch is 50 % warm replay and 50 % target replay (the user's "polyak sampling").
  - diluted target (`append_target`): target rows go into the warm FIFO; sampling is uniform.
  - no-target control (`append_dr`): same as diluted target, but collection stays in box-A DR with uniform goals; no
    target sim.
  - target-only (`fresh`): the old recipe, target-only replay.
- **Encoder:** trained during adaptation by default (125 encoder steps per CRL scan, the pretraining ratio). It trains
  on the same buffers, with the same 50/50 instance split under half target. An extra ablation runs the h-arms with the
  encoder frozen (`*_encfrozen`).
- **Eval:** before adapting and after every chunk, in the target sim. 30 goals (15 LEFT / 15 RIGHT) × 20 launches,
  paired seeds, hit10 within 600 steps. The no-target control runs once per seed and is evaluated on all 4 targets.
- **Code:**
  - Main script: `scripts/goal_conditioned_rl/adapt_warm_jg0_dr.py`.
  - Launcher: `scripts/goal_conditioned_rl/mps/run_adapt_11_2_warm_mps.sh`.
  - Summary: `scripts/goal_conditioned_rl/summarize_adapt_11_2_warm.py`.
  - `context_encoder.py` gained the optional `lengths` and `mix` arguments; omitting them keeps the old behaviour.
- **Runs:** `runs/crl/adapt_11_2_warm/`, with `summary.md`, `plots/warm_curves.png` and `plots/warm_after_bars.png`.
  22 processes under CUDA MPS on one GH200, 01:10–02:34 CST.

### Choices and deviations
- **Per-lane pre-roll.** Each of the 10 lanes is its own encoder instance, and h for a lane comes from its own pre-roll.
  A lane's steps 1000–2000 go into a second instance slot but reuse the first slot's h; this keeps the pre-roll count
  at 10.
- **The no-target control (`append_dr`) re-draws DR parameters every 1000 steps,** as in pretraining. Its own pre-rolls therefore give it
  18,000 CRL rows rather than 19,000.
- **The warm-up is a fresh frozen-policy fill,** not the replay that pretraining ended with (that replay was not saved).
- **The targets differ from the first 11.2 run** (target0–3 vs test20/27/40/48), so absolute numbers are not directly
  comparable. Target-only is the in-run reference.
- **The oracle arm uses the true normalised parameters as context;** there is no encoder for it.

## Results
hit10 (%), mean over 12 (seed, target) pairs; after = end of the 20k budget. gap = Δright − Δleft per pair (± se).

### Targets
| target | specialist L / R | DR arms before L / R |
|---|---|---|
| target0 | 99 / 99 | 77 / 75 |
| target1 | 96 / 98 | 92 / 92 |
| target2 | 93 / 95 | 69 / 65 |
| target3 | 98 / 98 | 73 / 67 |

### Δ left / Δ right / gap by condition
| arm | half target (`mix`) | diluted target (`append_target`) | no-target control (`append_dr`) | target-only (`fresh`) |
|---|---|---|---|---|
| baseline | −2.6 / −13.7 / −11.2 ± 6.1 | +1.1 / −4.1 / −5.2 ± 3.7 | +0.9 / −7.4 / −8.2 ± 5.1 | −22.6 / −39.6 / −17.0 ± 5.2 |
| h → critic (enc trained) | −8.2 / −16.0 / −7.7 ± 4.8 | −3.4 / −12.2 / −8.8 ± 3.3 | −8.6 / −4.9 / +3.7 ± 2.0 | −20.2 / −22.7 / −2.5 ± 4.7 |
| h → critic (enc frozen) | −5.9 / −12.7 / −6.8 ± 3.3 | −3.2 / −7.3 / −4.2 ± 3.0 | −4.7 / −8.9 / −4.2 ± 2.4 | −18.2 / −23.5 / −5.3 ± 3.2 |
| h → actor + critic (enc trained) | −12.3 / −4.3 / +8.0 ± 5.3 | −1.7 / −2.1 / −0.4 ± 3.6 | −6.1 / −1.7 / +4.3 ± 6.3 | −21.0 / −23.0 / −2.0 ± 4.0 |
| h → actor + critic (enc frozen) | −12.1 / −10.3 / +1.8 ± 4.6 | −5.8 / −4.5 / +1.3 ± 4.7 | −8.8 / −3.9 / +4.9 ± 4.6 | −16.6 / −23.0 / −6.4 ± 2.4 |
| oracle → actor + critic | −20.8 / −24.7 / −3.9 ± 2.9 | −2.2 / −1.6 / +0.6 ± 4.8 | −8.0 / −0.6 / +7.3 ± 7.2 | −32.9 / −37.1 / −4.2 ± 5.2 |

Per target (arms and seeds pooled), after L / R:

| target | before | half target | diluted target | no-target control | target-only |
|---|---|---|---|---|---|
| target0 | 77 / 75 | 65 / 58 | 76 / 69 | 70 / 69 | 53 / 47 |
| target1 | 92 / 92 | 79 / 78 | 89 / 88 | 88 / 89 | 61 / 56 |
| target2 | 69 / 65 | 63 / 55 | 70 / 61 | 63 / 61 | 57 / 44 |
| target3 | 73 / 67 | 63 / 53 | 66 / 60 | 67 / 62 | 52 / 40 |

The full curves are in `summary.md` and `plots/warm_curves.png`. Target-only drops after the first chunk; diluted
target and the control are flat within noise, and half target drifts down slowly.

## Interpretation
- **The fresh-replay collapse of the first 11.2 run is an artefact of the tiny replay,** not of target data as such.
  Warm replay fixes it.
- **Warm replay does not turn parameter updates into adaptation.**
  - With diluted target, the target data is too diluted to matter.
  - With half target, the target half of each batch comes from about 50–200 LEFT-goal episodes in one environment. That
    hurts both sides, and oracle hurts most. A plausible cause, untested, is that the contrastive negatives become
    narrow, as in target-only.
  - In every case the left goals do not move toward the specialist ceiling.
- **For the spec's argument** ("parameter-space adaptation trades held-out goals for adapted goals"), this setup still
  gives no clean trade-off. Adapted goals never gain, and the held-out penalty is only clearly above the control's
  noise in target-only.
- **Noise level:** the eval has 300 launches per side, about ±2.5 points binomial se per pair. Pair-to-pair std is
  10–20 points. Single gaps of 5–8 points with se of 3–6 should not be over-read.
- **Not run:** more updates, a lower learning rate, other mix ratios, or a larger target budget.
