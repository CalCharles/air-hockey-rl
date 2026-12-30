# Experiment logbook

This branch records studies of contrastive reinforcement learning (CRL) for air hockey. The [agent logbook](agent_logbook.md) records the corresponding work and handoffs. Times use America/Chicago with numeric UTC offsets. Entries use the next available experiment ID across the repository's existing branch logbooks. Earlier [dated notes](../notes/scratch/experiments/INDEX.md) retain their original timestamps.

## Table of contents

- [E095 — Compensating for a two-step delay with frozen CRL](#e095)

<a id="e095"></a>

## E095 — 2026-12-29 23:27:03 -06:00 — Compensating for a two-step delay with frozen CRL

A linear forecast fitted on 5,000 target steps without reward improved juggling in all ten randomized simulators and gave no improvement in the simulator calibrated to the robot.

**Question** Can we compensate for delayed actions by changing only the observation that the pretrained actor sees?

**Timing and status** Complete. The heading marks the first forecast pilot launch. The campaign audit finished at 23:39:08 −06:00 on December 29. This entry and its figure were prepared on December 30 from the saved results.

**Setup** The actor and center goal stayed fixed. For each simulator and seed, ridge regression predicted the next 100 ms of observed motion from five observation frames and six issued commands. The comparison uses the saved 5k checkpoint, before the other 35k steps of reward-based search. Each evaluation used matched launches, capped at 250 steps, outside the training budget.

**Results** The score counts steps with the puck on the far half of the table. Each ± value is the sample standard deviation across three adaptation seeds after averaging targets within each seed. The frozen actor was scored once per target.

| Simulators | Launches per policy per target | Frozen | With forecast | Improved target/seed pairs |
| --- | ---: | ---: | ---: | ---: |
| Five original S2 targets | 512 | 29.89 | 38.12 ± 0.35 | 15/15 |
| Five fresh draws | 256 | 28.40 | 35.57 ± 0.58 | 15/15 |
| Robot-calibrated simulator | 512 | 16.98 | 16.72 ± 0.02 | 0/3 |

![Paired frozen and forecast scores for each simulator. All ten randomized targets improve, while the calibrated simulator drops 0.27 points.](assets/experiments/E095/forecast.png)

The largest gain came on `s2_0` at +15.21 points. On the calibrated simulator, hits rose from 1.00 to 1.90 ± 0.42 per episode while successful returns remained rare. The [plot script](../scripts/goal_conditioned_rl/s2_forecast_plot.py) reads the [saved run table](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/runs.csv).

**Interpretation and limits** The forecast helped the frozen center policy cope with delay across the sampled dynamics. The experiment leaves open whether the actor retains its ability to reach other goals. All results are from simulation.

**Artifacts and reproduction** See the [method, diagnostics and reproduction commands](experiments/2026-12-29_23-27_crl-dynamics.md), [paired differences](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/contrasts.csv) and [full 40k comparison](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes.md). The archive is `/datashelf1/mrudolph/s2_routes_20261230`.

**Related tasks** [A096 — Original campaign](agent_logbook.md#a096) and [A097 — Forecast audit and handoff](agent_logbook.md#a097).
