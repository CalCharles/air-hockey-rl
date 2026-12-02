# A DR box centred on the nominal sim (box N1): feasibility, specialists, and the 4 arms

- **Date**: 2026-11-30 21:55 UTC (15:55 CST)
- **Status**: done (specialists 15:52–18:07, Phase 2 18:07–20:43 CST, node c612-102)
- **Follows**: [`2026-11-30_06-20_dr-feasibility-box-and-specialists.md`](2026-11-30_06-20_dr-feasibility-box-and-specialists.md) (box A) and
  [`2026-11-30_11-55_crl-dr-feasible-box-arms-vs-specialists.md`](2026-11-30_11-55_crl-dr-feasible-box-arms-vs-specialists.md) (Phase 2 on box A)
- **Run dirs**:
  - probes: `runs/crl/dr_feasibility/` (`nominal_centred_mobility_grid.json`, `nominal_centred_reach_grid.json`,
    `nominal_centred_boxes.json`, `nominal_centred_candidates.json`, `n1_box.json`, `specialists_n1.json`)
  - no-DR all4 reference on N1: `runs/crl/jg0_drn1_nodr_eval/all4_nodr_s0/`
  - specialists: `runs/crl/specialists_n1/<env>_s0/`
  - Phase 2: `runs/crl/jg0_drn1/<arm>_s{0,1,2}/`
- **Configs**: `configs/crl/jg0_dr_context_n1/`

## Why

Box A excluded the nominal sim (paddle_damping 17 > 15). The user wants DR whose **mean is the nominal (all4) sim**,
because a policy trained there plus real-robot fine-tuning is known to work, with ranges as close to ±25 % as
feasibility allows.

## Box search (physics probes, all corners)

- **paddle_damping cannot be randomized symmetrically around 17.** The nominal paddle travels 16 cm in 8 steps, and
  the usable limit is about 10–13 cm (damping-18 specialist: 10 cm, 71 %). Worst-corner travel for a symmetric damping
  range: ±0 % → 16 cm (kp and density at nominal) / 9.6 cm (both ±25 %); ±2 % → 14 / 8.3 cm; ±4 % → 12 / 7.2 cm; ±6 % → 10 / 6.0 cm.
  Damping is therefore **fixed at 17**.
- **With the slower paddle, strike reach limits the puck parameters.** Sensitivity at the worst corner shows reach
  is limited by low puck_restitution (dominant), low kp, heavy puck, strong gravity and high puck_damping. Paddle density
  and the walls do not matter for reach. A grid over (kp, restitution, puck_density, gravity, puck_damping) shows
  puck_restitution must stay within ±5–10 %.
- **Two candidates, every corner verified:**
  - N1: min travel 11.5 cm, worst reach −0.595.
  - N2: N1 with paddle_density ±10 % and restitution ±5 %; 13.1 cm, −0.72.
  - The user chose **N1**.

### Box N1 (uniform, symmetric: mean = nominal)

| parameter | nominal | N1 range | ± |
|---|---|---|---|
| paddle_damping | 17 | 17 (fixed) | 0 |
| pid_kp | 9038 | 8134.2–9941.8 | 10 % |
| pid_ki | 1928.7 | 1735.8–2121.6 | 10 % |
| paddle_density | 3000 | 2250–3750 | 25 % |
| puck_restitution | 1.2626 | 1.1363–1.3889 | 10 % |
| puck_density | 3000 | 2250–3750 | 25 % |
| gravity | −0.73 | −0.876 to −0.584 | 20 % |
| puck_damping | 0.11 | 0.0825–0.1375 | 25 % |
| end_wall_restitution | 0.55 | 0.4125–0.6875 | 25 % |
| side_wall_restitution | 0.90 | 0.80–1.0 | 11 % (capped at 1.0) |

## Specialists (16, baseline CRL on one fixed environment, 12.5M steps, 1 seed)

- **4 corners**:
  - travel-worst: heavy paddle, low kp/ki (11.5 cm);
  - reach-worst: heavy damped puck, strong gravity, low restitution, low kp (−0.595);
  - the worst-reach corner with a light, high-gain paddle;
  - the exact antipode of the reach-worst corner (light, lively puck, weak gravity).
- **12 interior points**: a Latin hypercube over the 9 randomized parameters (seed 20261130), so each parameter's range
  is covered in 12 strata.
- **Nominal**: already has a specialist (`runs/crl/specialists/nominal_s0`, 94/96 %).

## No-DR reference: the all4 policy on N1's eval sets (best checkpoint, 2 launches)

| test_id | ood_all | ood_axis | nominal | targets (16 + nominal) |
|---|---|---|---|---|
| 75.1 | 64.4 | 79.1 | 98.6 | 72.9 |

Per target:
- travel-worst corner 26, reach-worst corner 24;
- light-paddle corner 93, antipode 99;
- interior 99 / 27 / 36 / 61 / 99 / 100 / 74 / 63 / 80 / 97 / 96 / 69.

The nominal-trained policy does not cover N1. The specialists will show whether its failures are learnable.

## Code changes (behind the new config only; box A and the precursor are unchanged, checked)

- `dr_params._ood_box_axis` skips a parameter with a zero-width range, so there are no duplicate "axis" sets for fixed
  damping.
- `train_jg0_dr.h_probe_metrics` averages R² over randomized parameters only.
- `train_jg0_dr` `init_encoder=<path>` (default off): eval-only runs (`total_steps=0 init_policy=...`) of an encoder
  arm load the saved encoder too. On box A ctx_critic_s0 it reproduces the original best-checkpoint eval
  (test_id 89.4 vs 89.6 %). It was a fallback in case runs had to be stopped before the job ended; it wasn't needed.
- `test_context_encoder.py` pins `jax_default_matmul_precision=highest`. On GPU, TF32-like matmuls made the
  exact shuffle-invariance check differ by about 1e-4. All 6 tests pass on CPU and GPU.

## Results

### Specialists (12.5M steps; test_id = 64 × 35 goals × 2 launches of the one environment)

hit10 / dropped / stop in %. "no-DR all4" = the nominal-trained all4 policy in that environment (70 episodes).

| environment | travel | reach | best ckpt | final ckpt | no-DR all4 |
|---|---|---|---|---|---|
| travel-worst corner (heavy paddle, kp/ki −10 %) | 11.5 cm | −0.93 | 88.8 / 22 / 79 | 72.7 / 45 / 57 | 26 |
| **reach-worst corner** (heavy damped puck, strong gravity, restitution −10 %, kp −10 %, heavy paddle) | 11.6 cm | −0.60 | **74.6** / 48 / 57 | 61.2 / 57 / 42 | 24 |
| light high-gain paddle, worst-reach corner | 21.9 cm | −0.93 | 96.1 | 95.2 | 93 |
| antipode of the reach-worst corner | 21.8 cm | −0.94 | 99.3 / 3 / 87 | 99.2 / 4 / 89 | 99 |
| 12 interior (LHS) | 12.8–20.6 cm | −0.93 to −0.94 | **91.6–99.2** (median 96.2) | 84.9–99.2 | 27–100 (median 77) |

- The light-paddle corner's process was killed by the host OOM killer (16 concurrent runs, 117 GB RAM) after
  training finished, during its final eval. Its best and final checkpoints were re-evaluated separately with the same
  eval sets (`reeval_best/`, `reeval_final/`, merged into `final_eval.json`).
- **Every interior point is learnable at ≥ 92 %**, including the two where the nominal policy fails (interior01 27 →
  96 %, interior02 36 → 97 %).
- **The two slow corners are hard but learnable**: travel-worst 89 %, reach-worst 75 %. That is the same
  "hard but feasible" level as box B / restitution −33 % in the box A study (~80 %). Both are corners where every
  slowing parameter is at its limit at once, so they bound the box's hardest 1/512.

### Phase 2 on N1 (4 arms × 3 seeds, 18:07–20:43 CST, no failures)

All runs early-stopped at 18–22M steps (24M cap not reached); best checkpoints at 6–10M. Full tables, progress and
plots: `runs/crl/jg0_drn1/summary.md`, `runs/crl/jg0_drn1/plots/`.

Best checkpoint (selected on val_id), mean ± std over 3 seeds, hit10 %:

| arm | test_id | ood_all | ood_axis | nominal | targets (17) | test_id dropped | test_id stop |
|---|---|---|---|---|---|---|---|
| baseline | 80.1 ± 2.7 | 73.5 ± 1.4 | 80.5 ± 3.0 | 84.8 ± 4.4 | 77.6 ± 2.1 | 22.7 | 45.0 |
| h → critic | 82.2 ± 1.7 | 72.8 ± 1.3 | 83.3 ± 0.8 | 93.8 ± 2.9 | 77.9 ± 2.7 | 15.9 | 38.8 |
| h → actor + critic | 83.1 ± 2.4 | 71.8 ± 2.4 | 83.0 ± 3.4 | 93.3 ± 4.7 | 80.6 ± 2.6 | 15.8 | 39.3 |
| oracle → actor + critic | **84.9 ± 2.2** | 60.7 ± 3.0 | **85.8 ± 1.8** | 92.9 ± 2.0 | 80.0 ± 3.1 | 17.5 | 43.9 |
| *reference: all4, no DR (1 seed)* | 75.1 | 64.4 | 79.1 | **98.6** | 72.9 | 25.5 | 39.5 |

Final checkpoints (18–22M) are much lower for every arm, the baseline included: test_id 57–66 %, versus 84 % for the
box A baseline. Under N1, training past about 8M degrades all arms, so the val_id-selected checkpoint matters.

### Gap: DR arms (best checkpoint) vs specialists on the same environment

| environment | specialist | baseline | h → critic | h → actor + critic | oracle | no-DR all4 |
|---|---|---|---|---|---|---|
| nominal | 95.7 | 85.2 ± 4.7 | 93.3 ± 3.7 | 93.8 ± 3.7 | 92.9 ± 1.2 | 98.6 |
| **interior01** (kp −7 %, restitution −8 %, puck_damping +14 %, end wall −25 %) | 94.3 | **47.6 ± 1.8** | 49.5 ± 12.5 | 50.5 ± 8.2 | 83.3 ± 3.7 | 27 |
| **interior02** (light paddle −20 %, heavy puck +23 %, gravity +15 %) | 95.7 | **68.1 ± 1.8** | 64.8 ± 10.5 | 61.4 ± 13.2 | 80.5 ± 9.9 | 36 |
| interior07 | 95.7 | 76.2 ± 5.3 | 73.3 ± 2.9 | 81.9 ± 7.0 | 59.5 ± 3.4 | 63 |
| interior03 / 06 / 11 | 90–97 | 72–82 | 79 | 80–87 | 81–88 | 61–74 |
| the other 6 interior points | 93–100 | 81–98 | 89–96 | 90–98 | 81–94 | 80–100 |
| **travel-worst corner** | 91.4 | **33.8 ± 1.8** | 32.9 ± 2.0 | 50.0 ± 7.1 | 51.0 ± 9.4 | 26 |
| **reach-worst corner** | 75.7 | **24.3 ± 0.0** | 24.8 ± 0.7 | 24.3 ± 0.0 | 36.7 ± 7.1 | 24 |
| light-paddle corner / antipode | 96–100 | 94–98 | 89–97 | 91–99 | 74–82 | 93–99 |

(The specialist column is the summarizer's: the better of best and final checkpoint on its 70-episode target eval.)

## Conclusion

1. **N1 works as a nominal-centred DR box.** Every parameter's mean is the nominal value. All 16 probed environments
   are learnable by a specialist (interior 92–99 %, slow corners 75–89 %). DR policies trained on it keep nominal
   performance high: the context arms 93–94 %, the baseline 85 %, against 99 % for the nominal-only policy.
2. **DR beats the nominal-only policy on the box** (test_id 80–85 vs 75 %, targets 78–81 vs 73 %), but loses a little
   at nominal itself.
3. **The specialist gap is clear and sits in specific environments**, not just at the corners:
   - interior01: 94 % specialist vs 48–51 % for the learned arms;
   - interior02: 96 vs 61–68 %;
   - the travel-worst corner: 91 vs 33–51 %;
   - the reach-worst corner: 76 vs 24–37 %.
   - On the remaining environments the DR policies are within about 0–20 points of the specialists.
   - These are natural spec 11.2 targets: environments inside the training distribution where a policy trained directly
     on the target dynamics succeeds and the DR policy does not.
4. **Context arms.** h → actor + critic is the best learned arm this time (83.1 test_id, 80.6 targets; on box A it was
   the worst). h → critic matches it at nominal (94 vs 85 % baseline). The differences between learned arms are within
   about 1 seed std on test_id. The oracle is best in distribution (84.9) and on interior01/02, but again worst on
   ood_all (61 %, 50 % drops).
5. **Every arm degrades after its 6–10M peak.** Final checkpoints are 57–66 % on test_id.

## Not done

Spec 11.2 (parameter-space adaptation) is not started in this experiment. A separate script
`scripts/goal_conditioned_rl/adapt_jg0_dr.py` appeared at 18:04, written outside this session, and targets the box A
runs.
