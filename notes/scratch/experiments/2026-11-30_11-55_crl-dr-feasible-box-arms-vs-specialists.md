# CRL under the feasible DR box: 4 arms × 3 seeds vs specialists trained directly on each environment

- **Date**: 2026-11-30 11:55 UTC (runs 09:10–11:50 UTC = 03:10–05:50 CST)
- **Status**: done
- **Follows**: [`2026-11-30_06-20_dr-feasibility-box-and-specialists.md`](2026-11-30_06-20_dr-feasibility-box-and-specialists.md) (box A, specialists) and the precursor [`2026-11-30_00-29_crl-dr-context-encoder-precursor-results.md`](2026-11-30_00-29_crl-dr-context-encoder-precursor-results.md)
- **Run dirs**: `runs/crl/jg0_drfeas/<arm>_s{0,1,2}/`; `runs/crl/jg0_drfeas/summary.md`; plots in `runs/crl/jg0_drfeas/plots/`; specialists in `runs/crl/specialists/`
- **Configs**: `configs/crl/jg0_dr_context_feasible/*.yaml`, launched with `CFGDIR=configs/crl/jg0_dr_context_feasible ROOT=runs/crl/jg0_drfeas SEEDS="0 1 2" scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh`

## Question

1. With DR restricted to box A (every environment solvable by direct training), does CRL learn under DR, and does a
   dynamics context help?
2. Is there a gap between DR-trained policies and specialists trained directly on the target dynamics? That gap
   is the research gap the user wants to expose.

## Setup

- **The same 4 arms as the precursor**: baseline; h → critic; h → actor + critic; oracle (true parameters) → actor
  + critic. Same code and `high` precision.
- **Box A**: ±25 % on every parameter, except paddle_damping [12.75, 15.0] and puck_restitution [1.073, 1.578].
- **50M cap, with early stopping**: stop when val_id hit10 has not improved for 12M steps, after 16M. Every run
  stopped between 16M and 24M; best checkpoints came at 4–12M. Wall clock 2.7 h for all 12 runs.
- **Eval sets**:
  - test_id: 64 sets in box A
  - ood_all: 64 sets outside the box by 20–100 % of each half-width, kept only if physically feasible
  - ood_axis: 19 sets
  - nominal: the sim centre (damping 17), which is outside box A
  - targets: the 14 specialist environments

## Results

Best checkpoint (selected on val_id), mean ± std over 3 seeds; hit10 / drop / stop in %.

| arm | test_id | ood_all | ood_axis | nominal (damping 17) | test_id drop | ood_all drop | test_id stop |
|---|---|---|---|---|---|---|---|
| baseline | 85.7 ± 2.8 | 76.9 ± 1.6 | 67.5 ± 4.7 | 25.7 ± 0.0 | 8.6 | 23.8 | 33.1 |
| h → critic | **87.6 ± 2.1** | **79.8 ± 2.4** | 73.9 ± 4.5 | 33.3 ± 6.7 | 3.9 | 17.9 | 21.9 |
| h → actor + critic | 80.4 ± 2.5 | 68.5 ± 4.5 | 67.3 ± 3.4 | 27.1 ± 2.0 | 11.0 | 21.1 | 27.0 |
| oracle → actor + critic | 81.7 ± 1.3 | 50.6 ± 10.3 | 77.6 ± 1.3 | 56.2 ± 6.4 | 16.9 | 70.2 | 8.9 |
| *reference: all4, no DR (1 seed)* | 82.0 | 66.7 | **90.1** | **98.6** | 53.0 | 63.5 | 1.8 |

The reference row is the original all4 policy trained without DR at the nominal sim
(`runs/crl/jg0_ablations_50M/jg0_all4_s0/best_policy.msgpack`, 50M), evaluated afterwards on the identical eval sets
with 2 launches per goal (`runs/crl/jg0_drfeas_nodr_eval/all4_nodr_s0/`; added 2026-11-30 at the user's request).
It is a single seed. Its "dropped" counts episodes where the puck drops at any point in the 600 steps. The policy often
passes the puck through the goal and then loses it, and outside nominal it almost never holds the puck at the goal (stop
1.8 % vs 96 % at nominal).

The final checkpoints are lower for the context arms (test_id 59–68 %) and hold up for the baseline (83.7 %): the
context arms degrade after their peak, as in the precursor.

### Gap: DR arms (best checkpoint) vs specialists on the same environment

| environment | in box A? | specialist | baseline | h → critic | h → actor + critic | oracle | *all4 no DR (1 seed)* |
|---|---|---|---|---|---|---|---|
| target0 | yes | 100 | 76.7 ± 15.0 | 81.9 ± 2.4 | 73.8 ± 5.3 | 70.0 ± 6.2 | 95.7 |
| target1 | yes | 95.7 | 97.1 ± 4.0 | 96.7 ± 1.3 | 91.4 ± 3.1 | 79.5 ± 0.7 | 90.0 |
| target2 | yes | 94.3 | 71.4 ± 11.1 | 74.3 ± 6.2 | 63.8 ± 10.2 | 73.8 ± 4.7 | 80.0 |
| target3 | yes | 97.1 | 67.6 ± 14.8 | 76.2 ± 4.7 | 67.1 ± 6.1 | 73.8 ± 3.6 | 92.9 |
| box A reach-worst corner | yes (corner) | 95.7 | 85.2 ± 3.4 | 84.3 ± 3.5 | 78.6 ± 7.0 | 64.8 ± 15.4 | 60.0 |
| **box A mobility-worst corner** | yes (corner) | **97.1** | **28.6 ± 1.2** | 37.6 ± 9.4 | 25.7 ± 1.2 | 36.2 ± 6.7 | 85.7 |
| nominal (damping 17) | no | 95.7 | 26.2 ± 0.7 | 33.8 ± 6.6 | 27.6 ± 2.7 | 55.2 ± 6.7 | 98.6 |
| extreme combo (damping 17) | no | 90.0 | 39.0 ± 6.7 | 54.8 ± 10.5 | 33.8 ± 1.8 | 52.4 ± 14.7 | 70.0 |
| damping 17.5 | no | 91.4 | 25.7 | 26.7 | 25.7 | 37.1 ± 5.1 | 50.0 |
| restitution −33 % / box-B / box-Nom reach corners | no | 80–81 | 24–26 | 24–26 | 24–26 | 25–27 | 24–26 |

### Where inside the box the DR policies fail

Paddle mobility of the test_id sets ranges from 0.20 to 0.27 m; most of box A sits at the ~0.27 m workspace-limited
maximum. Best-checkpoint hit10 by mobility:

| mobility | n | baseline | h → critic | oracle |
|---|---|---|---|---|
| 0.26–0.30 m | 49 | 0.90 | 0.89 | 0.83 |
| 0.24–0.26 m | 10 | 0.78 | 0.83 | 0.79 |
| 0.20–0.24 m | 5 | 0.39–0.66 | 0.60–0.85 | 0.70–0.79 |

The correlation of per-set hit10 with mobility is 0.72 for the baseline and 0.37–0.45 for the context arms.

## Conclusion

1. **Removing the infeasible environments fixed DR training.** test_id hit10 rose from 57–61 % (precursor, ±25 %)
   to **80–88 %**. Training episodes reach 400–700 steps instead of ~100.
2. **The gap is clear.**
   - Specialists trained directly on a target environment reach **90–100 %** on every box-A environment tested.
   - The best DR policy reaches **67–97 %** on random interior targets (−3 to −30 points).
   - It reaches only **26–38 %** on the box's own slow-paddle corner (damping 15, heavy paddle, low kp), against
     97 % for that corner's specialist.
   - Just outside the box (nominal damping 17, damping 17.5) the DR policies collapse to ~26 % (the oracle reaches
     37–55 %), while specialists get 91–96 %.
   - The DR policy specializes to the fast-paddle majority of its distribution and can't serve the slow-paddle part.
     A specialist trained there can. This is the gap for spec 11.2: whether parameter-space fine-tuning of the DR
     policy toward such a target closes it without hurting the other goals.
3. **Context helps a little in distribution and where it matters most.** h → critic is the best arm in
   distribution (87.6 vs 85.7, within seed noise) and lowers drops (3.9 vs 8.6 %). In the slow-paddle sets it holds
   0.60–0.85 vs the baseline's 0.39–0.66. The oracle helps most on slow-paddle environments just outside the box
   (nominal 56 % vs 26 %).
   - But h → actor + critic is again the weakest learned arm.
   - All context arms degrade after their peak more than the baseline (final checkpoints 59–68 vs 84 %).
   - The oracle is again worst on ood_all (51 % vs 77 %, 70 % drops).
4. **Not done**: spec 11.2 (parameter-space adaptation of the DR policy toward a target with 20k transitions).
   The natural targets are the slow-paddle corner and target2/target3, where the gap is largest.
