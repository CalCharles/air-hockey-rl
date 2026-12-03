# Spec 11.2 redo from a saved, sanity-checked warm buffer: half target / diluted target / no-target control / target-only on the specialist targets

- **Date**: 2026-12-02 22:46 UTC start (16:46–19:21 CST; host lovelace, 4× Quadro RTX 6000)
- **Status**: done
- **Follows**: [2026-12-01_02-40](2026-12-01_02-40_crl-11-2-warm-replay-ablations.md) (same protocol; this run
  re-does it from saved buffers after checking them, encoder-trained arms only)
- **Run dirs**: `runs/crl/adapt_11_2_warm2/` (`buffer_check.md`, `summary.md`, `plots/warm_curves.png`,
  `plots/warm_after_bars.png`; saved buffers `<arm>_s<seed>/warm_replay.npz`, 3.2 GB in total)
- **Code**: `scripts/goal_conditioned_rl/adapt_warm_jg0_dr.py` (new `--save-replay`, `--load-replay`,
  `--pretrain-eval`), launcher `scripts/goal_conditioned_rl/run_adapt_11_2_warm2.sh`, summaries
  `scripts/goal_conditioned_rl/summarize_adapt_11_2_warm2.py` (buffer check) and `summarize_adapt_11_2_warm.py`
  (adaptation, unchanged)

The 12-01 run removed the target-only collapse by warming the 1M replay first. It never checked whether that warm
buffer actually puts the policy back where pretraining had it. This run does that check first (stage 1). It then
saves the buffers and re-runs the adaptation from them (stage 2). Two questions:
1. Does adapting from a validated warm buffer improve the LEFT goals, and at whose expense?
2. Do the 12-01 conclusions hold?

## Legend: the four replay conditions
Same as 12-01. All four start from the same box-A best checkpoint and its saved warm buffer, and get the same 20k env
steps and 2000 updates. They differ only in what the replay holds and where the 20k new steps are collected.

| name in this note | code / run name | replay when adapting starts | the 20k new steps are collected in | target data in each batch |
|---|---|---|---|---|
| **target-only** | `fresh` | empty (the original 11.2 recipe) | target sim, LEFT goals | 100 % |
| **half target** | `mix` | warm 1M DR buffer + a separate target buffer | target sim, LEFT goals | 50 %, fixed (1024 of 2048) |
| **diluted target** | `append_target` | warm 1M DR buffer; target rows join the same FIFO | target sim, LEFT goals | ~2 % (uniform sampling) |
| **no-target control** | `append_dr` | warm 1M DR buffer; new rows join the same FIFO | box-A DR, uniform goals (never the target sim) | 0 % |

The no-target control means "just keep training from the best checkpoint". This run also scores it with
pretraining's own eval (stage 1), so it is the reference every other condition is compared against.

**Answer (on this setup).**
- **The warm buffer is a faithful stand-in for pretraining's replay.**
  - The checkpoints re-score within 0.2 points of their pretraining test_id hit10.
  - Training 20k source-sim transitions on the warm buffer costs −4 to −6 points of val_id in three arms. Pretraining
    itself lost −4.5 to −5.7 (−11 for h → actor + critic) over the 2M steps after its best checkpoint.
  - The oracle averages −7.8 ± 7.3, driven by one seed (−22).
- **Stage 2 reproduces 12-01 within noise.** Every cell is within about 1.5 std err of its 12-01 value.
- **Still no condition clearly improves the adapted (LEFT) goals.**
  - The largest mean gain is +1.2 ± 3.2 (h → actor + critic, diluted target).
  - The DR policies stay 15–25 points below the specialists, who reach 94–99 %.
- **Diluted target vs the no-target control (new paired comparison).**
  - For the two encoder arms, diluted target ends +3.8 ± 2.3 (h → critic) and +4.8 ± 2.2 (h → actor + critic)
    LEFT points above the control.
  - The baseline is at −1.1 ± 2.0 and the oracle at +2.5 ± 5.0.
  - This is the first hint that target data does anything. It is about 2 std err, and the 12 pairs come from 3 seeds,
    so it is weak.
- **Half target hurts both sides.** The oracle is again worst: LEFT −22.2, and −19.6 ± 3.7 below the control.
- **The left-vs-right asymmetry is clear only in target-only for the baseline** (gap −19.9 ± 3.4, negative in 12/12
  pairs).
  - Under the warm conditions the baseline's gaps (−7 to −11) are the same size as its no-target control gap
    (−10.7 ± 5.0).
  - So they are not caused by target data.

## Setup
- **Base policies:** the box-A best checkpoints, 4 arms × 3 seeds (`runs/crl/jg0_drfeas/<arm>_s<seed>/best_policy`,
  [2026-11-30_11-55](2026-11-30_11-55_crl-dr-feasible-box-arms-vs-specialists.md)), copied from the GH200 node.
- **Targets:** target0–3, the box-A specialist environments (`runs/crl/dr_feasibility/specialists.json`), as in 12-01.
- **Stage 1: buffer check** (all 12 runs at once, 16:46–17:27 CST).
  1. **Warm-up fill**, policy and encoder frozen: 3 rounds × 500 lanes × 1000 steps of box-A DR with uniform goals and
     a 100-step random pre-roll, as in 12-01. It is saved to `warm_replay.npz`: 1M CRL rows, plus 1500 encoder
     instances for the h-arms.
  2. **Pretraining's own eval on the checkpoint**: the same items and seeds as `train_jg0_dr.py`, on the full 5 × 7
     lattice. val_id uses 16 sets × 1 launch (the eval that picked the best checkpoint). test_id uses 64 sets ×
     2 launches (the final eval). The target L/R "before" evals are as in 12-01.
  3. **No-target control** (`append_dr`): 20k DR steps and 2000 updates on the warm buffer. Pretraining's val_id eval
     runs after every 5k chunk, and test_id at the end. This is compared with pretraining's own val_id change over the
     2M steps (8000 updates) after its best checkpoint.
- **Stage 2: adaptation** (17:27–19:21 CST). Half target, diluted target and target-only on each target, each from
  the saved buffer (`--load-replay`, 0.3 s instead of a ~3 min refill). The no-target control comes from stage 1.
- **Adaptation recipe, unchanged from 12-01:**
  - 20k env steps = 10 lanes × 2000 steps, in 4 chunks.
  - Target conditions do one 100-step pre-roll per lane, giving 19,000 CRL rows and LEFT goals only.
  - U = 2000 updates, batch 2048, Adam state continued from the checkpoint. The encoder trains during adaptation.
- **Eval:** before and after every chunk in the target sim, 30 goals (15 LEFT / 15 RIGHT) × 20 launches with paired
  seeds, hit10 within 600 steps. Specialists are re-scored with the same eval.
- **Compute:** 12 processes, 3 per GPU, no MPS, 5 env workers each.

### Choices and deviations from 12-01
- **No frozen-encoder copies** (`*_encfrozen`). In 12-01 they were within about 5 points of the trained encoder.
  This run has 12 adaptation runs instead of 18.
- **A different GPU** (Turing, so no TF32). The same weights score slightly differently. For example, the arms'
  pooled LEFT "before" is 75.9 / 81.5 / 75.1 / 74.9 here vs 76.5 / 81.6 / 74.8 / 77.1 in 12-01.
- **The warm fill is regenerated with the 12-01 seeds.** It is not bit-identical across GPUs.
- **Std err here uses ddof = 1.** 12-01's gap se used ddof = 0, which is about 4 % smaller. The 12-01 cells quoted
  below are recomputed with ddof = 1.
- **Pairs are not independent.** 12 pairs = 3 seeds × 4 targets, and the no-target control is one run per seed,
  evaluated on all 4 targets. Treat std err as optimistic.

## Results

### Stage 1: is the warm buffer a faithful starting point?
hit10 %, mean ± std err over 3 seeds (`runs/crl/adapt_11_2_warm2/buffer_check.md`).

**Same weights, pretraining's eval: the pipeline reproduces pretraining.**

| arm | val_id pretraining | val_id re-eval | test_id pretraining | test_id re-eval |
|---|---|---|---|---|
| baseline | 88.3 ± 0.5 | 87.6 ± 1.4 | 85.7 ± 2.0 | 85.9 ± 1.7 |
| h → critic | 88.1 ± 1.6 | 88.2 ± 1.4 | 87.6 ± 1.5 | 87.5 ± 1.3 |
| h → actor + critic | 81.8 ± 2.0 | 79.3 ± 3.3 | 80.4 ± 1.8 | 80.3 ± 1.7 |
| oracle → actor + critic | 82.6 ± 1.4 | 82.3 ± 0.9 | 81.7 ± 0.9 | 81.5 ± 0.6 |

**Buffer contents: the frozen-policy fill vs pretraining's collection in the rounds its replay held at the best step.**

| arm | episode length pre / fill | drop % pre / fill | collect hit10 % pre / fill |
|---|---|---|---|
| baseline | 574 ± 32 / 603 ± 6 | 36.3 ± 3.5 / 33.0 ± 0.7 | 65.8 ± 2.9 / 69.6 ± 0.6 |
| h → critic | 530 ± 43 / 641 ± 16 | 41.2 ± 4.7 / 28.8 ± 1.8 | 66.0 ± 3.7 / 75.4 ± 2.7 |
| h → actor + critic | 622 ± 18 / 603 ± 28 | 30.9 ± 2.0 / 33.0 ± 3.1 | 69.0 ± 1.2 / 66.6 ± 1.1 |
| oracle → actor + critic | 464 ± 35 / 552 ± 47 | 48.5 ± 3.9 / 38.7 ± 5.2 | 61.8 ± 4.2 / 70.4 ± 3.1 |

The frozen best policy collects somewhat better data than the earlier, still-changing policies that filled
pretraining's buffer. That is clearest for h → critic and the oracle.

**Buffer in use: 20k source-sim transitions / 2000 updates on the warm buffer (the no-target control).**

| arm | val_id before | 5k | 10k | 15k | 20k | Δ val_id | Δ test_id | pretraining Δ val_id (+2M after best) |
|---|---|---|---|---|---|---|---|---|
| baseline | 87.6 | 84.0 | 82.9 | 83.2 | 81.5 | −6.0 ± 3.9 | −4.5 ± 3.7 | −5.7 ± 1.6 |
| h → critic | 88.2 | 81.5 | 85.3 | 82.1 | 84.0 | −4.2 ± 2.0 | −4.3 ± 2.0 | −4.5 ± 1.5 |
| h → actor + critic | 79.3 | 72.7 | 77.0 | 76.7 | 75.0 | −4.3 ± 4.0 | −3.8 ± 2.9 | −11.1 ± 1.5 |
| oracle → actor + critic | 82.3 | 75.9 | 76.7 | 72.7 | 74.5 | −7.8 ± 7.3 | −8.6 ± 7.2 | −4.4 ± 2.1 |

- The loss matches or is below pretraining's own post-best drop in three arms.
- In the oracle it comes from seed 2 alone: −22.1 val_id. The other seeds moved +1.6 and −2.9.
- In every arm most of the loss lands in the first 5k chunk (500 updates) and then stays flat. Pretraining loses a
  similar amount, but over 8000 updates.
- The likely reason is that the best checkpoint was the peak of noisy val_id evals. Pretraining's evals swing about ±5
  points between checkpoints, so any update moves the policy off that peak. This is untested: pretraining has no evals
  between its 2M-step checkpoints.

### Targets
| target | specialist L / R | DR arms before L / R |
|---|---|---|
| target0 | 99 / 99 | 75 / 75 |
| target1 | 98 / 98 | 91 / 92 |
| target2 | 94 / 96 | 69 / 67 |
| target3 | 97 / 97 | 73 / 67 |

### Δ left / Δ right / gap by condition
hit10 points, mean over 12 (seed, target) pairs; after = end of the 20k budget. gap = Δright − Δleft per pair
(± std err), with the number of pairs where gap < 0. *12-01 value in italics (encoder-trained arms only).*

| arm | half target (`mix`) | diluted target (`append_target`) | no-target control (`append_dr`) | target-only (`fresh`) |
|---|---|---|---|---|
| baseline | −2.1 / −13.3 / −11.2 ± 6.8 (8/12) *(−2.6 / −13.7 / −11.2)* | +1.0 / −6.3 / −7.3 ± 3.6 (7/12) *(+1.1 / −4.1 / −5.2)* | +2.1 / −8.6 / −10.7 ± 5.0 (8/12) *(+0.9 / −7.4 / −8.2)* | −17.9 / −37.8 / −19.9 ± 3.4 (12/12) *(−22.6 / −39.6 / −17.0)* |
| h → critic | −6.3 / −17.1 / −10.8 ± 4.2 (9/12) *(−8.2 / −16.0 / −7.7)* | −3.7 / −7.9 / −4.2 ± 3.6 (8/12) *(−3.4 / −12.2 / −8.8)* | −7.5 / −5.6 / +2.0 ± 4.4 (4/12) *(−8.6 / −4.9 / +3.7)* | −20.2 / −20.6 / −0.4 ± 3.7 (8/12) *(−20.2 / −22.7 / −2.5)* |
| h → actor + critic | −7.2 / −6.5 / +0.8 ± 5.3 (5/12) *(−12.3 / −4.3 / +8.0)* | +1.2 / −1.4 / −2.7 ± 5.3 (5/12) *(−1.7 / −2.1 / −0.4)* | −3.5 / −3.1 / +0.4 ± 4.1 (4/12) *(−6.1 / −1.7 / +4.3)* | −22.9 / −23.1 / −0.2 ± 3.9 (5/12) *(−21.0 / −23.0 / −2.0)* |
| oracle → actor + critic | −22.2 / −26.6 / −4.4 ± 5.6 (7/12) *(−20.8 / −24.7 / −3.9)* | −0.1 / −6.1 / −6.0 ± 6.4 (6/12) *(−2.2 / −1.6 / +0.6)* | −2.6 / +0.9 / +3.5 ± 5.3 (5/12) *(−8.0 / −0.6 / +7.3)* | −32.9 / −39.1 / −6.1 ± 6.6 (8/12) *(−32.9 / −37.1 / −4.2)* |

Std err of Δ left / Δ right alone is 2–6 points per cell; see `summary.md` for std.

### Against the no-target control (new)
After the 20k budget, condition minus control, paired per (seed, target); hit10 points, mean ± std err.

| arm | half target L / R | diluted target L / R | target-only L / R |
|---|---|---|---|
| baseline | −4.2 ± 2.4 / −4.7 ± 4.6 | −1.1 ± 2.0 / +2.3 ± 2.3 | −19.9 ± 2.7 / −29.2 ± 3.9 |
| h → critic | +1.2 ± 2.8 / −11.6 ± 6.3 | **+3.8 ± 2.3** / −2.4 ± 4.8 | −12.7 ± 4.0 / −15.1 ± 7.2 |
| h → actor + critic | −3.7 ± 3.1 / −3.4 ± 2.7 | **+4.8 ± 2.2** / +1.7 ± 2.8 | −19.3 ± 3.7 / −19.9 ± 3.3 |
| oracle → actor + critic | −19.6 ± 3.7 / −27.5 ± 5.0 | +2.5 ± 5.0 / −7.1 ± 4.9 | −30.3 ± 2.8 / −40.0 ± 3.7 |

Per target (arms and seeds pooled), after L / R:

| target | before | half target | diluted target | no-target control | target-only |
|---|---|---|---|---|---|
| target0 | 75 / 75 | 64 / 57 | 78 / 70 | 71 / 68 | 51 / 46 |
| target1 | 91 / 92 | 79 / 73 | 90 / 86 | 90 / 88 | 61 / 53 |
| target2 | 69 / 67 | 61 / 55 | 69 / 62 | 68 / 63 | 55 / 45 |
| target3 | 73 / 67 | 65 / 52 | 69 / 60 | 67 / 65 | 46 / 36 |

The full curves are in `summary.md` and `plots/warm_curves.png`.
- Target-only drops after the first chunk and does not recover.
- Diluted target and the control stay flat within noise.
- Half target drifts down slowly. The oracle drops at once (LEFT 75 → 59 after 5k).

## Interpretation
- **The warm-buffer recipe is validated.**
  - Re-scored checkpoints match pretraining.
  - Continued source-sim training on the frozen-policy buffer loses about what pretraining itself lost after its best
    checkpoint.
  - The 12-01 adaptation numbers were therefore not distorted by an unrepresentative buffer, and this run reproduces
    them.
  - In practice the same recipe costs nothing: save the real pretraining replay with the checkpoint, and load it before
    adapting. These saved buffers stand in for it.
- **Judge adaptation against the no-target control, not against "before".** Any training from a val-selected peak
  costs 3–8 points.
  - Against the control, diluted target gives the encoder arms a small LEFT edge (+4 to +5, about 2 std err).
  - Their RIGHT goals are unchanged (−2.4 ± 4.8 and +1.7 ± 2.8).
  - That is the direction 11.2 predicts for the adapted goals, without a clear held-out cost. It is small and needs
    more seeds before it counts.
- **Warm replay still does not turn parameter updates into real adaptation.**
  - No condition moves the LEFT goals toward the specialist ceiling. The best cells end 15–25 points below it.
  - Half target and target-only, which weight the ~19k target rows heavily, damage both sides. The likely cause, still
    untested, is the narrow contrastive negatives from ~50–200 LEFT-goal episodes in one environment.
- **For the spec's argument** ("parameter-space adaptation trades held-out goals for adapted goals"), there is still
  no clean trade-off. The held-out penalty is clearly above the control only in target-only, and there the adapted
  goals lose too.
- **Noise level:** about ±2.5 points binomial se per pair (300 launches per side), and 10–20 points pair-to-pair std.
  Single gaps of 5–8 points with se of 3–6 should not be over-read.

## Next (not run; the user decides)
- More seeds for diluted target vs the no-target control on the encoder arms, to confirm or kill the +4–5 LEFT edge.
- Variants are now cheap because each run loads its buffer in under a second instead of refilling:
  - a lower learning rate or more updates,
  - other mix ratios between 2 % and 50 %,
  - a larger target budget (needs a small change to the buffer's target slots),
  - harder targets with a low starting LEFT score, such as N1's interior01/02 or the slow corners (that needs N1
    buffers).
- Save the real replay at the best checkpoint in `train_jg0_dr.py` for future pretraining runs, so no frozen-policy
  fill is needed.
