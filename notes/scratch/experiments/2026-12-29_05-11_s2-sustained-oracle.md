# S2 oracle with the sustained juggling transfer recipe

- **Started** 2026-12-29 05:11 UTC on sp1, sp2 and sp3. All 18 trainings and evaluations finished.
- **Reproduce** with the [recipe and commands](../../../docs/s2-sustained-oracle.md). The source snapshot in `/datashelf1/mrudolph/s2historical28/source/` contains the new wrappers with base commit `704ad5a`. The original trainer and simulator match the historical branch.
- **Evidence** in the [per-seed metrics](2026-12-29_05-11_s2-sustained-oracle-assets/metrics.csv) and `/datashelf1/mrudolph/s2historical28/`. The [November reference](2026-11-03_08-19_new-sim-from-scratch-convergence-cap7000.md) describes the original proxy experiment. The [S2 transfer study](2026-12-28_17-43_s2-crl-online-td3.md) used a much smaller target-data budget.

## What changed

**The historical recipe recovered sustained juggling on S2_1, S2_2 and S2_4.** The other targets also learned to return the puck. S2_0 had a median rally of 45.1 seconds and S2_3 reached 125.2 seconds. Their loss rates compounded over the 500-second test.

![Fraction of rallies still in play over 500 seconds for raw 2M, raw stop and averaged policies on all five S2 targets and the real-plant proxy](2026-12-29_05-11_s2-sustained-oracle-assets/survival.png)

The curves use the same 100 long-test launches for each of three training seeds. Each panel shows one simulator. An episode ending at the time limit with the puck still in play is a timeout. A terminal loss on the final step counts as a loss.

| S2 policy | 12.5 s timeouts | Hits per short episode | 500 s timeouts | Hits per long episode | Returns across center per long episode |
|---|---:|---:|---:|---:|---:|
| Previous direct TD3 at 2M | 314/15,000 (2.1%) | 1.46 | 0/1,500 | 1.46 | 0.96 |
| Historical recipe at 2M, raw | 8,958/15,000 (59.7%) | 4.86 | 22/1,500 (1.5%) | 25.85 | 24.13 |
| Historical recipe at stop, raw | 13,772/15,000 (91.8%) | 6.13 | 264/1,500 (17.6%) | 87.54 | 85.14 |
| Historical recipe at stop, averaged | 14,452/15,000 (96.3%) | 6.80 | 828/1,500 (55.2%) | 176.41 | 175.27 |

The 2M comparison changes the architecture, training horizon, shaping and optimizer settings together. It cannot identify a single cause. Comparing raw and averaged actors at the same stop isolates the choice of weights within each training run. The largest change was on S2_2, from 6.3% to 92.7% long survival.

## Results for the averaged actors

The first two numeric columns give the selected steps and long-test timeouts in training seed order 0, 1, 2. Hits are incoming impacts. A return requires the puck to cross center after a new hit. Averages include losses. Median duration is capped at 500 seconds. Reward is the mean undiscounted, unshaped upper-half reward over the long test.

| Target | Stop in M | Long timeouts per 100 by seed | Short timeout | Long timeout | Median seconds | Mean hits | Mean returns | Mean reward |
|---|---|---|---:|---:|---:|---:|---:|---:|
| S2_0 | 5 / 5 / 5 | 1 / 0 / 0 | 87.2% | 0.3% | 45.1 | 54.87 | 53.72 | 825.6 |
| S2_1 | 5 / 7 / 5 | 93 / 100 / 96 | 99.9% | 96.3% | 500 | 224.63 | 223.70 | 6,857.0 |
| S2_2 | 5 / 5 / 7 | 92 / 90 / 96 | 99.9% | 92.7% | 500 | 266.00 | 265.33 | 6,500.5 |
| S2_3 | 5 / 5 / 5 | 8 / 0 / 19 | 95.4% | 9.0% | 125.2 | 125.56 | 124.05 | 2,302.0 |
| S2_4 | 5 / 5 / 5 | 75 / 73 / 85 | 99.4% | 77.7% | 500 | 211.02 | 209.54 | 6,264.8 |
| Proxy control | 5 / 9 / 7 | 96 / 0 / 84 | 64.2% | 60.0% | 500 | 91.42 | 90.79 | 4,573.4 |

All 15 S2 jobs met the historical convergence rule. **Converged losses and training return do not guarantee a 500-second rally.** Keep the long test when comparing new methods. Each policy specializes in its own simulator with unchanged damping and action scale. The oracle uses full simulator access. It is a reference for a future adaptation experiment, with no robot interaction, CRL fine-tuning or post-SWA critic fit in this sweep.

Proxy seed 0 reproduced the archived 96/100. Seed 1 never learned and stopped under the historical low-return rule at 9M. Seed 2 survived 84/100. The historical five-seed mean was 94%. We kept the same three seeds for every simulator and did not replace weak runs. An early CUDA error on S2_2 seed 2 required one clean restart at the same settings. The failed attempt is archived separately.

## Reuse and checks

Under `/datashelf1/mrudolph/s2historical28/` the actor bundle for a run is `runs/<target>_s<seed>/swa/`. For example, `runs/s2_2_s0/swa/model.pth` is the averaged seed-0 actor. Keep its YAML and RMA metadata together with the weights. See `selection.json` in the parent for the raw checkpoint and the averaging window. The original actor-training arguments are distinct from the later frozen-actor critic-fit arguments.

- `videos/sustained_5x.mp4` and `videos/sustained_1x.mp4` show the first long-test launch on all six simulators for training seed 0. Lost panels freeze. `videos/targets.mp4` compares the previous 2M policy, the new 2M policy, the selected raw policy and the averaged policy. Each `videos/s2_N.mp4` shows the first three short launches.
- `metrics.csv`, `progress.csv`, `validation.csv` and the per-run `evaluation/<policy>/episodes_<cap>.csv` retain the individual outcomes. The short and long tests use different launches. Every comparison within one horizon reuses the same launch seeds across methods and constructs a fresh simulator per episode.
- `test_archive.log` records the check against the historical evaluator on 1,100 launches. Steps, reward and contact frames matched. Replaying the previous direct-TD3 baseline with fresh resets gave 314 short timeouts. Small differences from the earlier audit trace to reusing a simulator across starts.
- `verified.json` and `integrity.json` record the configuration and checkpoint checks. All averaged tensors matched a fresh average of the listed source actors. The 2M evaluations on the cluster and SP nodes produced identical episode CSVs. The 59,400 new policy episodes comprise 18 runs × 3 checkpoints × 1,100 starts. Baseline replays and progress checks are separate.
