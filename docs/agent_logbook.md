# Agent logbook

These entries cover the CRL transfer work on `crl-td3-finetuning`. Times use America/Chicago with numeric UTC offsets. Task IDs continue independently from experiment IDs, starting after the highest task ID in the existing branch logbooks. See the [experiment logbook](experiment_logbook.md) for scientific findings and [AGENTS.md](../AGENTS.md) for maintenance rules.

## Table of contents

- [A097 — Isolate and document the reward-free forecast](#a097)
- [A096 — Compare three routes for adapting frozen CRL](#a096)

<a id="a097"></a>

## A097 — 2026-12-30 11:14:04 -06:00 — Isolate and document the reward-free forecast

The checkpoint audit confirmed that the 5k comparison changed the observations while keeping the original actor and center goal fixed.

**Scope** Document the dynamics adaptation separately from downstream learning using the research-logbooks format. The heading is a documentation milestone.

**Work and decisions** Compared each `forecast/before` record with its matched `frozen` baseline. Kept the calibrated simulator separate to show where the method failed. Added logbooks, a reproducible figure and links from both READMEs. This branch had dated experiment notes and no logbook files. Existing branch records used IDs through E094 and A095.

**Deliverables** [Methods and reproduction](experiments/2026-12-29_23-27_crl-dynamics.md), [plot script](../scripts/goal_conditioned_rl/s2_forecast_plot.py), [figure](assets/experiments/E095/forecast.png) and [per-run data](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/runs.csv).

**Validation** Checked all 33 saved 5k checkpoints against `base.pt`, including the actor tensors, zero goal coefficients, 5,000 collection steps, predictor shape and unchanged validity flags. Checked the hashes and matched initial observations for all 44 evaluation files and recomputed their scores and behavioral metrics from 17,408 episodes. The command `.venv/bin/python -m pytest -q tests/test_s2_*.py` passed 47 tests with three SWIG deprecation warnings. No new training or hardware evaluation was run for this entry.

**Related experiment** [E095](experiment_logbook.md#e095).

**Handoff** Complete. From `/scratch/cluster/mrudolph/documents/air-hockey-rl` on `crl-td3-finetuning`, follow the [figure command](experiments/2026-12-29_23-27_crl-dynamics.md#rebuild-the-figure) to inspect the recorded result without rerunning the simulator. Generated `logs/` remain outside Git. The next research question is whether the forecast improves goal reaching across the pretrained goal grid, especially on the calibrated simulator. No follow-up run is scheduled.

<a id="a096"></a>

## A096 — 2026-12-29 23:39:08 -06:00 — Compare three routes for adapting frozen CRL

The simulation campaign evaluated goal selection, residual actions and their combination under a shared budget of 40,000 interactions per adaptation.

**Scope** This entry was backfilled on December 30 from the [study note](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes.md), launch logs and archive. The heading marks completion of the campaign audit. The original CRL pretraining and goal distribution were preserved. Evaluation launches were separate from learning.

**Work and decisions** Compared TD3, low-dimensional policy search and a task-specific steering rule, with frozen and direct-action controls. Added five [fresh simulators](../configs/crl/sim2sim/s2_routes_check.json) to check the approach outside development targets. Jobs ran in tmux on sp1, sp2 and sp3 without Slurm job IDs. Stale code caused 60 startup failures before training. All affected jobs completed after a relaunch.

**Deliverables** [Study protocol and commands](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/protocol.md), [results](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/summary.csv) and the archive at `/datashelf1/mrudolph/s2_routes_20261230`. The archive includes `experiment/launcher.tar.gz`, `comparison.mp4` and standalone CPU exports under `policies/`.

**Validation** The [original audit](../notes/scratch/experiments/2026-12-30_05-03_s2-crl-routes-assets/audit.json) counted 537 completed adaptations and 261,632 main evaluation episodes. The archive matched 4,688 distinct run files on the hosts. The 90 TD3 prefixes count toward the final budgets only once.

**Related experiment** [E095](experiment_logbook.md#e095) isolates the first 5k steps. [A097](#a097) records the follow-up checks.

**Handoff** The campaign finished on `crl-td3-finetuning` from base commit `ae890de8` with the accompanying scripts. There are no pending jobs. The verified archive holds the checkpoints after cleanup of the temporary host copies. From the repository root, inspect `cat /datashelf1/mrudolph/s2_routes_20261230/analysis/audit.json` for the completed counts.
