# Can the CRL actor output layers learn the S2 juggling reward?

- **Date** 2026-12-28 16:51 UTC
- **Status** Done
- **Run directory** `/datashelf1/mrudolph/s2ft28/`
- **Configs** [S2 targets](../../../configs/crl/sim2sim/targets.json) and [juggling simulator](../../../configs/new_juggle/sysid_v2_hist4_realplant.yaml)

## Question

Does reward-based TD3 improve the goal-conditioned policy when only the actor mean layers can change?

## Setup

On sp1, sp2 and sp3 we compared three [collectors](2026-12-28_04-48_s2-crl-goal-sampling.md), five targets and three seeds. Each trial started with 10,000 frozen CRL steps and 2,000 fresh critic updates. Then 24,000 online steps supplied 4,800 critic and 2,400 actor updates. The [JAX learner](../../../scripts/goal_conditioned_rl/s2_finetune.py) kept ensemble selection and features frozen and penalized output drift. Evaluation used ten matched center-goal launches before and after each trial.

## Results

The diamonds show three-seed means. Individual seeds frequently changed in opposite directions.

![Change in return for each target and collector](2026-12-28_16-51_s2-crl-actor-heads-assets/changes.png)

Means and sample standard deviations are over the 15 target/seed pairs for each collector. Changes use the recorded initial score in each run.

| Collector | Before | After | Paired change |
| --- | ---: | ---: | ---: |
| Center | 36.84 ± 13.43 | 38.07 ± 14.46 | +1.23 ± 9.10 |
| Weighted | 37.23 ± 13.53 | 35.57 ± 9.67 | −1.66 ± 7.21 |
| Uniform | 36.87 ± 13.06 | 34.21 ± 10.55 | −2.67 ± 5.59 |

[All 45 trials](2026-12-28_16-51_s2-crl-actor-heads-assets/summary.csv). The `change` column measures return change. The `delta` column measures the actor kernel change.

## Conclusion

The center policy had a small average gain, with large variation across trials. Goal weighting provided no clear advantage here.

## Next

The [online TD3 study](2026-12-28_17-43_s2-crl-online-td3.md) updates every layer of one CRL member and adds a source policy trained with the downstream reward.
