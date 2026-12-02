# Which ±25 % DR environments are feasible for CRL? Physics probes + specialists → a feasible DR box

- **Date**: 2026-11-30 06:20 UTC start
- **Status**: done (Phase 1). Phase 2, the DR arms on the new box, has its own results file.
- **Follows**: [`2026-11-30_00-29_crl-dr-context-encoder-precursor-results.md`](2026-11-30_00-29_crl-dr-context-encoder-precursor-results.md)
- **Run dirs**:
  - probes: `runs/crl/dr_feasibility/` (`probes.json`, `box_search*.json`, `specialists.json`, `candidate_boxes.json`)
  - specialists: `runs/crl/specialists/<env>_s0/`
  - GIFs: `runs/crl/gifs/dr_sets/`
- **Code**:
  - `scripts/goal_conditioned_rl/dr_feasibility.py` (probes, corner search)
  - `scripts/goal_conditioned_rl/run_specialists.py`
  - `scripts/goal_conditioned_rl/render_jg0_dr_sets.py` (GIF of a DR policy in one parameter set)
  - `dr_params.DRSpace(ranges=…, feasible_fn=…)`, train_jg0_dr `dr.ranges` / `dr.feasibility` / `eval_targets` / `early_stop`
- **Phase 2 configs**: `configs/crl/jg0_dr_context_feasible/`

## Question

The precursor's ±25 % DR on 10 parameters capped every arm, the oracle included, near 60 % hit10. Are many sampled
environments infeasible? What per-parameter ranges contain only environments that CRL, trained directly on them,
can solve?

## Findings

1. **One parameter breaks the environment: paddle_damping.** Box2D damps the paddle as `v *= max(0, 1 − 0.05·c)`.
   The velocity kept per step is 0.36 at 12.75, 0.15 at the nominal 17, 0.05 at 19, and **0 for c ≥ 20**: the paddle
   cannot move. The GIF `oracle_pd21.gif` shows the paddle never leaving its start, with all 35 pucks dropped by
   2.4 s.
   - **In the precursor eval data,** sets with damping < 17.5 averaged 77 % best-checkpoint hit10, even OOD sets with
     every other parameter 30–50 % off. Sets with damping ≥ 19 sat at the 26 % never-touch floor. All arms agreed,
     the oracle and the no-DR policy included.
2. **Combinations matter through two physical quantities.**
   - **Paddle mobility** (lateral travel in 8 full-action steps) is near-additive in damping (dominant), paddle
     density (−) and kp (+); a linear fit gives R² 0.96. Mobility explains per-set hit10 better than damping alone
     (r = 0.90 vs −0.78). Damping 17 with a heavy paddle and low kp is already below 10 cm.
   - **Puck reach** (furthest point a straight full-speed strike sends the puck): a light paddle with a heavy, damped
     puck, strong gravity, low walls and low restitution falls short of the far goal row. None of these alone does.
   - **In the ±25 % box,** 32 % of environments have under 7 cm of mobility.
3. **A global % does not work.** Nominal damping sits about 6 % from the mobility cliff, so even a ±5 % box has
   corners below 10 cm and short of the far row.
4. **Box search over all 1024 corners** (each probe is monotone in each parameter, so a box's worst case is a corner):

   | box (others ±25 %, side wall ≤ 1.0) | min mobility | worst reach | failing corners |
   |---|---|---|---|
   | **A: damping [12.75, 15.0], restitution [1.073, 1.578]** | 17.7 cm | −0.93 | 0 % |
   | damping ≤ 14, restitution ±25 % | 21.5 cm | −0.93 | 0 % |
   | damping ≤ 15, restitution ±25 % | 17.7 cm | −0.72 | 1 % |
   | B: damping ≤ 16, restitution ≥ −15 % | 13.4 cm | −0.56 | 2 % |
   | contains nominal: damping ≤ 17, density ≤ 3000, kp ≥ 9038, restitution ≥ −15 % | 15.8 cm | −0.56 | 3 % |
   | global ±5 % / ±10 % / ±25 % | 9.9 / 5.2 / 0 cm | −0.60 / +0.16 / +0.36 | 8–50 % |

5. **Specialists** (baseline CRL trained directly on one environment, 12.5M steps, `high` precision; final eval on
   35 goals × 2 launches):

   | environment | mobility | reach | hit10 (best / final ckpt) |
   |---|---|---|---|
   | nominal | 16 cm | −0.94 | 0.94 / 0.96 |
   | extreme combo (paddle_density +25 %, puck_damping −25 %, gravity weakest, all restitutions max) | 13 cm | −0.94 | 0.90 / 0.90 |
   | box A mobility-worst corner | 18 cm | −0.94 | 0.97 / 0.90 |
   | box A reach-worst corner | 27 cm | −0.93 | 0.94 / 0.96 |
   | 4 random box-A targets | 26–27 cm | −0.93 | 0.94–1.00 / 0.81–0.97 |
   | damping 17.5 | 13 cm | −0.94 | 0.81 / 0.91 |
   | box B reach-worst corner | 14 cm | −0.56 | 0.80 / 0.80 |
   | contains-nominal box, reach-worst corner | 16 cm | −0.56 | 0.81 / 0.76 |
   | puck_restitution −33 % | 16 cm | −0.58 | 0.80 / 0.80 |
   | damping 18.0 | 10 cm | −0.83 | 0.71 / 0.71 |
   | damping 18.5 | 7 cm | −0.43 | 0.40 / 0.30 |

## Conclusion: the feasible DR box (box A)

| parameter | centre | precursor (±25 %) | **new range** |
|---|---|---|---|
| paddle_density | 3000 | 2250–3750 | 2250–3750 (±25 %) |
| puck_damping | 0.11 | 0.0825–0.1375 | ±25 % |
| gravity | −0.73 | −0.9125 to −0.5475 | ±25 % |
| side_wall_restitution | 0.90 | 0.675–1.0 | 0.675–1.0 (−25 %, capped) |
| end_wall_restitution | 0.55 | 0.4125–0.6875 | ±25 % |
| puck_restitution | 1.2626 | 0.947–1.578 | **1.073–1.578 (−15 % to +25 %)** |
| pid_kp | 9038 | 6778.5–11297.5 | ±25 % |
| pid_ki | 1928.7 | 1446.5–2410.9 | ±25 % |
| paddle_damping | 17 | 12.75–21.25 | **12.75–15.0 (−25 % to −12 %)** |
| puck_density | 3000 | 2250–3750 | ±25 % |

- **Every corner of box A passes both probes with margin,** and specialists solve its worst corners and random
  interior points at 90–100 %. Box A excludes the nominal damping of 17. Nominal itself is fine (0.94–0.96), but
  damping 17 combined with a heavy paddle and low kp is not.
- **The wider boxes are "hard but feasible" (~80 % specialist), not infeasible.** They are an option if
  environments where even a specialist loses ~20 % are acceptable.
- **The probes are necessary conditions calibrated by the specialists:** pass at ≥ 10 cm mobility and reach
  ≤ −0.58. The strike probe is somewhat pessimistic at reach −0.56 (specialists still get ~80 %).
- **Single seed per specialist,** 70-episode evals (±~5 %).
