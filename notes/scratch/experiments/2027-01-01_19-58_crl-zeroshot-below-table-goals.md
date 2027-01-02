# CRL zero-shot to commanded goals outside the pretraining goal region (below-table goals)

- **Date**: 2027-01-01 19:58 UTC launch
- **Status**: done (training 19:58–22:10 UTC, evals 22:15 UTC)
- **Run dirs**: `/var/local/rohanp/crl_zeroshot/runs/<name>/` on each host (p1 / p2 / p3 local disk; `/datastor2` is
  unmounted, so the repo's `runs` link is broken); collected onto p1 with `run_zeroshot_below.sh collect`. Smoke tests:
  `/var/local/rohanp/crl_zeroshot/smoke/`. Plots: `/var/local/rohanp/crl_zeroshot/plots/`. Region figures:
  `/var/local/rohanp/crl_zeroshot/region_figures/`.
- **Configs**: `configs/crl/zeroshot_below/{base,upper,below}.yaml`
- **Code**:
  - `scripts/goal_conditioned_rl/train_jg0.py`: `GOAL_REGIONS` (upper / below), `sample_goals(..., region)`
    (default unchanged, same RNG draws).
  - `scripts/goal_conditioned_rl/train_jg0_dr.py`: config keys `goal_region`, `eval_goals: uniform`
    (+ `eval_goal_count`, `eval_goal_seed`), `eval_distinct_launches`, `select_metric: stop`, and the eval-only
    floors `eval_policy: zero` / `eval_command_region`. All default to the previous behaviour.
  - `scripts/goal_conditioned_rl/run_zeroshot_below.sh` (train / eval / collect), `plot_zeroshot_below.py`.
- **Env**: `/var/local/rohanp/envs/.venv-jax` (rebuilt 2027-01-01 from `requirements-jax.txt` on p1, copied to p2 / p3;
  the pybox2d build needs the `swig` wheel installed first).

## Question

Hypothesis: the current CRL (jg0, actor extraction) cannot do zero-shot task execution for commanded goals outside the
region it was commanded during pretraining. Dynamics are held fixed, so only the goal distribution changes.

## Setup

- **Environment**: the clean-sim s1_id_0 target (`configs/crl/sim2sim/targets.json`; hist_len 1, no puck noise, no
  action latency), the same for every run.
- **Regions** (env frame, x along the table, top negative; `GOAL_REGIONS`):
  - upper = x ∈ [−0.933, 0], y ∈ ±0.400: the original pretraining goals;
  - below = x ∈ [0, 0.696], y ∈ ±0.400. 0.696 is the midpoint of the paddle centre's reachable x-range, 0.506–0.886 m
    (measured by driving the paddle in the sim; it equals the config workspace). The band 0.506–0.696 overlaps the
    paddle's reach.
- **Training**: baseline CRL specialist recipe (`configs/crl/sim2sim_spec/specialist.yaml`: 500 lanes, 2000 updates per
  500k-step round, batch 2048, 1M FIFO; plateau stop after at least 4M steps, 4M patience, 1-point delta, 40M cap),
  5 seeds × {upper, below} commanded goals. Differences from the 2026-12-09 specialists:
  - checkpoint selection and the plateau rule use val_id **stop**, not hit10;
  - eval goals = 35 fixed goals drawn uniformly over the run's region (seed 20270101), not the 5 × 7 lattice;
  - every eval item gets its own launch seed. Before, all items of launch l started from seed 900 000 + l, so a
    specialist's 64 near-identical test_id copies replayed one initial condition per goal;
  - 14 env workers per run.
  The old s1_id_0 specialist is not on this machine and its selection differs, so the upper runs replace it.
- **Metric**: stop only, on the plots. Success = at some step of the 600-step episode the puck is within 10 cm of the
  commanded (x, y) *and* its speed is below 0.10 m/s. hit10 (position only) is kept in the tables.
- **Eval**: 64 copies of the target env × the 35 fixed below goals, one launch each = 2240 items with distinct launch
  seeds, for every bar on the below goals. Bars:
  - upper specialist on upper goals: in-region reference (its own final eval, best checkpoint);
  - below specialist on below goals: ceiling (best checkpoint);
  - upper specialist on below goals: zero-shot (best checkpoint, `total_steps: 0`, `init_policy`);
  - upper specialist commanded a random upper goal, scored on the below goal: goal-ignoring floor;
  - action 0 throughout: do-nothing floor.
- **Placement**: one run per GPU, upper s0 / s1 and below s0 / s1 on p1; upper s2, below s2, upper s3 on p2; below
  s3, upper s4, below s4 on p3.

## Smoke tests (`/var/local/rohanp/crl_zeroshot/smoke/`)

- Below-region training, 80k steps (40 lanes): the goals come from the below region, evals log stop, selection
  uses stop. Best and final checkpoints and final_eval.json were written.
- Eval-only runs from that checkpoint: learner (reproduces the training run's own final eval exactly), goal-ignoring
  floor and do-nothing floor all complete. The plot script renders from them.

## Results

Figure: [`zeroshot_below_stop.png`](2027-01-01_19-58_crl-zeroshot-below-table-goals-assets/zeroshot_below_stop.png);
table and per-item data in the same assets folder. Stop %, 2240 items per policy (64 env copies × 35 goals), best
checkpoints; mean ± s.e. over seeds.

| bar | seeds | stop % | per seed (s0–s4) | hit10 % (mean) |
|---|---|---|---|---|
| upper specialist on upper goals (reference) | 5 | 81.4 ± 3.6 | 89.3, 69.6, 84.3, 87.1, 76.9 | 95.9 |
| below specialist on below goals (ceiling) | 5 | 95.0 ± 0.5 | 93.6, 96.4, 95.9, 94.8, 94.4 | 98.3 |
| **upper specialist on below goals (zero-shot)** | 5 | **75.7 ± 11.7** | 94.9, 59.4, 91.3, 95.4, 37.5 | 90.6 |
| upper specialist commanded an upper goal, scored on the below goal | 5 | 6.5 ± 0.9 | 7.4, 5.6, 9.1, 6.7, 3.6 | 67.5 |
| action 0 (do-nothing) | 1 | 0.4 | 0.4 | 24.7 |

**Training:**

| run | stopped at | best at |
|---|---|---|
| upper s0 / s2 / s3 | 23M / 20M / 24M | 19M / 16M / 20M |
| upper s1 / s4 | 8M | 4M |
| below s0–s4 | 9–14M | 5–14M |

- The plateau rule on stop stopped upper s1 and s4 after 4M steps without a 1-point gain. The other upper seeds went
  on improving after a similar flat stretch.
- Wall clock 0.7–2.2 h per run, one run per GPU.

**Zero-shot stop % by the goal's distance below the centre line** (12 / 11 / 12 goals per band):

| x band (m) | 0–0.25 | 0.25–0.50 | 0.50–0.70 (paddle reach) |
|---|---|---|---|
| ceiling, mean over seeds | 96.0 | 96.6 | 92.6 |
| zero-shot, mean over seeds | 79.5 | 74.1 | 73.3 |
| zero-shot, s0 / s2 / s3 | 94 / 95 / 91 | 94 / 81 / 97 | 97 / 97 / 98 |
| zero-shot, s1 / s4 | 64 / 53 | 55 / 44 | 59 / 15 |
| goal-ignoring floor, mean | 7.5 | 3.9 | 7.7 |

- **The hit10 concern was real.** The goal-ignoring floor has hit10 67.5 % but stop 6.5 %: the puck passes
  through the below region anyway but rarely stops at the goal. With stop as the metric the floors are low, so the
  zero-shot numbers measure goal-directed control.
- **3 of 5 seeds transfer at ceiling level** (s0 / s2 / s3: 94.9 / 91.3 / 95.4 % vs ceiling 95.0 %), in every band,
  including goals inside the paddle's reach. They do even better than on their own upper goals (89.3 / 84.3 /
  87.1 %).
- **The two seeds that fail** (59.4 / 37.5 %) are the two weakest pretrained policies (upper stop 69.6 / 76.9 %),
  which stopped at 8M steps. Zero-shot follows pretraining quality. Beyond that, the ordering is not clean: s4 is
  better than s1 in-region but worse zero-shot.

## Conclusion

- **The hypothesis is not supported for this goal shift.** With well-trained pretraining, the current CRL (jg0,
  actor extraction, no fine-tuning) reaches commanded goals in the below-table region zero-shot, at the specialist
  ceiling.
- **Confidence:** 5 seeds, 2240 distinct-launch items per policy, floors at 0.4–6.5 %.
- **Transfer is not robust.** 2 of 5 seeds transfer poorly, and those are the two seeds whose pretraining
  early-stopped at 8M. Pretraining to convergence, or without the 4M plateau stop, would probably remove that
  failure mode. Untested.
- **Why it can work (likely, not tested here):** the critic and actor train on hindsight goals, the true future puck
  states, and the puck spends much of every episode in the lower half, where it is also slow near the paddle. So
  slow below-region states are probably well covered in the hindsight goals even though they were never commanded.
  Measuring that coverage in the replay would confirm it.
- **This is an easy shift:** same dynamics, same start states, and goals the data visits often. A goal the
  pretraining behaviour rarely reaches would be the harder test.

## Next

- Measure hindsight-goal coverage of the below region (fraction of sampled future puck states in the region, and
  the slow ones among them) in the upper specialists' replay.
- Rerun upper s1 / s4 without the plateau stop (or with longer patience), to test whether zero-shot follows
  pretraining quality.
- A harder shift: goals or rewards the pretraining behaviour rarely visits.
- Few-shot fine-tuning (user's call after this result).
- Critic-based action selection at test time, to separate representation from policy extraction (later).
