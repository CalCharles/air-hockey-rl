# Spec 11.2: parameter-space adaptation on the left goals, evaluated on left vs right

**Question.** Starting from the box-A DR CRL policies, does fine-tuning the network parameters in a new target sim, with data
commanded only at the LEFT goals, help those goals at the expense of the held-out RIGHT goals?

**Answer (on this setup).** Fine-tuning does not help any goal. Both sides lose 20–45 points of hit10 after the first 5k
target transitions and stay down. The right (held-out) goals do lose more than the left (adapted) goals, in every arm and
budget: paired Δright − Δleft = −2 to −24 points, and it is negative in 7–12 of 12 (seed, target) pairs. The asymmetry
the spec predicts is there, but it sits on top of a general collapse, so the result is "small-budget target-only fine-tuning
damages the policy, and damages the goals it did not see more", not "adapted goals improve while held-out goals degrade".

## Setup

- Base policies: the Phase 2 best checkpoints, 4 arms × 3 seeds (`runs/crl/jg0_drfeas/<arm>_s<seed>/best_policy.msgpack`,
  [2026-11-30_11-55](2026-11-30_11-55_crl-dr-feasible-box-arms-vs-specialists.md)).
- Targets: 4 box-A `test_id` sets drawn with seed 20261130: test20, test27, test40, test48.
- Goals: the 5 × 7 `lattice_goals` grid. LEFT = the 3 columns with y < 0 (15 goals, left in the GIFs); RIGHT = the 3 columns
  with y > 0 (15 goals); the middle column is unused.
- Budget: 20,000 target-sim transitions = 100-step random pre-roll (gives h) + 10 lanes × 1,990 CRL steps, collected
  online in 4 chunks (~5k each). Each episode is commanded a random LEFT goal (`EnvPool.set_goal_pool`).
- Updates: the unchanged jg0 CRL update (batch 2048, hindsight future-goal relabelling, Adam state continued from the
  checkpoint) on a fresh replay holding only target data. Sweep U = 500 / 2000 / 8000 total updates, spread evenly over the
  4 chunks (U/4 after each chunk). Each U starts from the same checkpoint.
- Eval: before adaptation and after every chunk, 30 goals × 20 launches (paired launch and pre-roll seeds across all
  evals), hit10 = puck within 10 cm of the goal at any point in 600 steps.
- Code: `scripts/goal_conditioned_rl/adapt_jg0_dr.py`, launcher `scripts/goal_conditioned_rl/mps/run_adapt_11_2_mps.sh`,
  summary `scripts/goal_conditioned_rl/summarize_adapt_11_2.py`. Runs: `runs/crl/adapt_11_2/` (`summary.md`,
  `plots/adapt_curves.png`, `plots/goal_delta_grid.png`). 12 processes under CUDA MPS on one GH200, 18:08–19:23 CST.

### Choices and deviations from the spec

- Encoder frozen; h is computed once, from one 100-step random pre-roll in the target sim, and used for every collected
  step and every replay row. The pre-roll counts toward the 20k budget. Oracle arm: h = the true normalised parameters.
  Baseline: no context.
- Fresh target-only replay (no source data mixed in), as agreed. No regulariser toward the source weights.
- Collection uses the policy's own sampling with lane ids spread over [0, 499], so both the ensemble-voted and per-head
  lanes are exercised, as in pretraining.
- Not run (deferred by the user): the 7-spread-goal control and the box-A test_id forgetting eval.

## Results

hit10 (%), mean ± std over 12 (seed, target) pairs; "after" is the end of the 20k budget.

| U | arm | left before | left after | Δ left | right before | right after | Δ right | Δright − Δleft (± se) | pairs < 0 |
|---|---|---|---|---|---|---|---|---|---|
| 500 | baseline | 82.2 | 59.7 | −22.5 | 85.1 | 40.4 | −44.8 | −22.3 ± 4.8 | 11/12 |
| 500 | h → critic | 83.3 | 64.4 | −18.9 | 77.8 | 44.6 | −33.2 | −14.3 ± 4.6 | 9/12 |
| 500 | h → actor + critic | 77.1 | 54.9 | −22.2 | 70.9 | 28.9 | −42.0 | −19.7 ± 5.0 | 11/12 |
| 500 | oracle → actor + critic | 81.8 | 45.7 | −36.1 | 80.1 | 36.5 | −43.6 | −7.5 ± 4.4 | 8/12 |
| 2000 | baseline | 82.2 | 63.0 | −19.2 | 85.1 | 42.0 | −43.2 | −23.9 ± 3.8 | 12/12 |
| 2000 | h → critic | 83.3 | 55.1 | −28.3 | 77.8 | 43.9 | −33.9 | −5.7 ± 4.1 | 8/12 |
| 2000 | h → actor + critic | 77.1 | 53.0 | −24.1 | 70.9 | 40.6 | −30.2 | −6.1 ± 3.1 | 8/12 |
| 2000 | oracle → actor + critic | 81.8 | 50.2 | −31.6 | 80.1 | 40.3 | −39.8 | −8.2 ± 4.8 | 8/12 |
| 8000 | baseline | 82.2 | 55.5 | −26.7 | 85.1 | 41.8 | −43.3 | −16.6 ± 1.5 | 12/12 |
| 8000 | h → critic | 83.3 | 52.0 | −31.3 | 77.8 | 44.6 | −33.2 | −1.9 ± 3.1 | 7/12 |
| 8000 | h → actor + critic | 77.1 | 49.8 | −27.4 | 70.9 | 35.0 | −35.9 | −8.5 ± 3.3 | 11/12 |
| 8000 | oracle → actor + critic | 81.8 | 46.1 | −35.7 | 80.1 | 35.4 | −44.6 | −8.9 ± 1.5 | 11/12 |

Curves over the budget (mean of 12 pairs, before → 5k → 10k → 15k → 20k), baseline at U = 2000:
left 82 → 47 → 61 → 58 → 63, right 85 → 44 → 50 → 45 → 42. The pattern is the same everywhere: a large drop after the
first chunk, partial recovery on the left over the next chunks, little or none on the right.

Per target (arms and seeds pooled) every target degrades on both sides; the weakest target (test48, before 68 / 63)
loses least on the left.

Per-goal map (`plots/goal_delta_grid.png`): every one of the 30 goals has a negative mean Δ in every arm × budget cell. On
the left the near-end goals (bottom rows) lose least (often −5 to −20); on the right the outermost column (largest y)
loses most (−45 to −60 in the baseline).

## Interpretation

- The CRL update on a 5–20k-transition target-only buffer is destructive on its own: 125 updates on the first 5k
  transitions already cost ~35 points on the adapted goals. Likely cause: a batch of 2048 contrastive pairs drawn from
  ~50 episodes at a handful of goals gives a very narrow positive/negative distribution, so the critic overfits and the
  actor follows it. More updates (U = 8000) do not recover; the left settles ~50–60 %.
- The extra loss on the right is consistent with the spec's claim (parameter updates for one goal set damage the
  others) and is largest for the baseline (−17 to −24 points paired gap). It is small and inconsistent for h → critic at
  U ≥ 2000.
- Because the adapted goals also get worse, this setup does not yet give a clean "parameter-space adaptation trades
  held-out goals for adapted goals" result. To get one, the adaptation itself has to help the left goals first, e.g.
  by mixing source replay into the batch, lowering the learning rate / freezing the critic, a larger target budget, or a
  harder target where the pre-adaptation left score is low. These were not run.
