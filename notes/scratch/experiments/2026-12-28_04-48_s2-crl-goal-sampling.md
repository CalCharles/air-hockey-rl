# Which CRL goals collect useful S2 juggling data?

- **Date** 2026-12-28 04:48 UTC
- **Status** Done
- **Run directory** `/datashelf1/mrudolph/s2goal27/`
- **Configs** [S2 targets](../../../configs/crl/sim2sim/targets.json) and [juggling simulator](../../../configs/new_juggle/sysid_v2_hist4_realplant.yaml)

## Question

Can selecting goals from observed juggling returns improve frozen CRL behavior in the [noisy S2 setting](2026-12-11_00-13_crl-s2s-s2-adaptation-200k.md)?

## Setup

We used the frozen `baseline_s0` ensemble on sp1, sp2 and sp3. The diagnostic evaluated 35 goals on 100 matched launches per target. Separately, each of four collection methods ran five independent 35,000-transition trials in each target. Adaptive methods first visited every goal once. The weighted collector mixed 90% softmax over standardized mean returns with 10% uniform sampling.

## Results

The grid shows how return, paddle contact and episode length vary across goals within each target.

![35-goal S2 heatmaps for five targets](2026-12-28_04-48_s2-crl-goal-sampling-assets/heatmap.png)

Each entry gives the mean and sample standard deviation across 25 target/trial averages. Trial means exclude the final episode if cut short by the budget.

| Collector | Episode return | Contact steps | Episode length |
| --- | ---: | ---: | ---: |
| Center | 30.15 ± 4.61 | 3.44 ± 0.57 | 78.69 ± 4.73 |
| Weighted | 28.19 ± 4.41 | 3.26 ± 0.40 | 74.77 ± 5.42 |
| Upper confidence bound | 27.83 ± 4.35 | 3.25 ± 0.45 | 74.42 ± 5.83 |
| Uniform | 27.33 ± 3.99 | 3.09 ± 0.38 | 72.53 ± 5.53 |

[Collector](../../../scripts/goal_conditioned_rl/s2_juggle.py) · [Plot code](../../../scripts/goal_conditioned_rl/s2_goal_plot.py) · [Grid values](2026-12-28_04-48_s2-crl-goal-sampling-assets/heatmap.csv) · [Trial means](2026-12-28_04-48_s2-crl-goal-sampling-assets/collection_means.csv)

## Conclusion

The fixed center had the highest mean collection return. These frozen trials leave open how the replay affects downstream learning.

## Next

The [actor-head pilot](2026-12-28_16-51_s2-crl-actor-heads.md) compares the same collection choices during reward-based adaptation.
