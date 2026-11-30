# FB training on the UT A40 Slurm cluster

How to launch online FB runs (the fast trainer, `scripts.fb.fast_training`) as sbatch arrays on the UT mll/ents cluster: nodes `slurm-node-001..011`, 8 × A40 each, 3-day maximum walltime. The Vista (TACC GH200) workflow is separate: see [`fb-slurm.md`](fb-slurm.md) and [`fb-50m.md`](fb-50m.md). Cluster facts, the job-cap rules and the sizing procedure come from the user's `slurm-cluster` agent skill (`../agent-skills/slurm-cluster/SKILL.md`).

## One-time setup

The repo `.venv` needs Metamotivo from the sibling checkout. It was installed on 2026-11-27; on a fresh venv run:

```bash
~/.local/bin/uv pip install --python .venv/bin/python -e ../metamotivo
```

W&B logging uses the account in `~/.netrc`, and compute nodes reach `api.wandb.ai`.

**Disk.** Write run outputs to `/datastor2/mrudolph/…` (no quota; 559 GB free on 2026-11-28), for example `/datastor2/$USER/air-hockey-rl-runs/fb/<bundle>`. Never use home: it has a quota of about 20 GB, and the first launch died there after 2 h with `Disk quota exceeded` ([E067](../../../docs/experiment_logbook.md#e067)). `/scratch/cluster/mrudolph`, which holds the repo, has a quota of about 300 GB and is nearly full (8.8 GB free). Each run's W&B files also go into its output directory. Measured on 2026-11-28: one full checkpoint is 0.34 GB at 1.25M steps and grows with the replay buffer up to its 1M-transition capacity; the trainer keeps the two latest checkpoints plus a small policy export every 250k steps. Before a sweep, check that (checkpoint size × 2 + exports) × runs fits.

## Configs

`configs/fb/fb_scratch_{full,current}_50M.yaml` start from scratch: random actions for the first 5,000 steps, then reward-free FB collection. Otherwise they are identical to the 50M continuation configs: the real-plant sim with 2-step action latency, batch 256, one update per step, z = 50, 300k inference samples, evaluation and checkpoints every 250k steps, and W&B with GIFs. `resume_latest: true` makes any rerun or continuation resume the run's own latest checkpoint.

## Launch

```bash
.venv/bin/python -m scripts.fb.ut_slurm.prepare \
  --root /datastor2/$USER/air-hockey-rl-runs/fb/<bundle> \
  --configs configs/fb/fb_scratch_full_50M.yaml configs/fb/fb_scratch_current_50M.yaml \
  --seeds 0 1 2 --runs-per-job 2 --cpus 4 --mem 16G \
  --time 3-00:00:00 --continuations 2 --continuation-time 1-00:00:00 --submit
```

`prepare` writes the following bundle; without `--submit`, review it and run `submit.sh` yourself:

- `configs/`: snapshots of the trainer configs.
- `tasks.txt`: one training command per run.
- `manifest.json`: git HEAD, dirty files and resources.
- `submit.sh`: submits once and refuses to submit twice.
- `logs/`: created before submission, since Slurm does not create log directories.

[`scripts/fb/ut_slurm/fb_array.sbatch`](../../../scripts/fb/ut_slurm/fb_array.sbatch) runs `--runs-per-job` runs side by side on one GPU. Each run writes its own log, `logs/run_<index>_<jobid>.log`, ending in `Run finished exit=<rc>`. The array task exits nonzero if any run failed. SIGTERM (from `scancel` or the time limit) is forwarded to the trainers.

**Continuations.** The trainer reads `SLURM_JOB_END_TIME`, saves a full checkpoint 5 minutes before the limit, and exits with status `paused_for_allocation`. `submit.sh` chains `--continuations` follow-up arrays with `afterany`, and each one resumes from those checkpoints. A run that has already reached its target prints `Already at target` and exits at once, so a spare continuation costs seconds. If a run still has not reached 50M after the last continuation, or a chain failed, delete any half-written `checkpoints/.saving_*` folders and submit a new chain on the same bundle with the `sbatch` line from `submit.sh` (see `resubmit_20261128.sh` in the 2026-11-27 bundle). `prepare` refuses an existing bundle.

Caveats:

- Each resume opens a **new W&B run** with the same name; filter by name to see the whole curve.
- The environment is reset at every resume.
- The bundle snapshots only the trainer YAMLs, not the code or the sim config. Keep the checkout unchanged while jobs are queued or running.

## Sizing (pilot, 2026-11-27)

The pilot ran two from-scratch runs (full + current, 30k steps) side by side on one A40 in an interactive allocation:

| Measure | Value |
|---|---|
| Throughput | 167–168 steps/s per run (average over 30k steps, including warmup and two evaluations) |
| CPU | ≈ 0.87 busy cores per run (one torch thread) |
| GPU | 3 % utilization, 1.7 GB memory for both runs |
| Host memory | 1.4–1.5 GB RSS per run at 30k steps; replay lives on the GPU |

The runs are CPU-bound, so two per GPU with 4 CPUs and 16 GB per array task is the default. 50M steps at about 167 steps/s is about 83 h, more than the 72 h limit, so each run needs one continuation of about 12 h. More runs per GPU would probably scale, since the GPU is nearly idle, but that is not measured yet: pilot R = 3 or 4 before relying on it. Re-measure with `job_efficiency.sh <jobid>` from the skill once a run has filled its 1M replay buffer.

## Speed

Set `compile_update: true` in the trainer config, or pass `--compile-update`, to run the same FB update through `torch.compile`: Inductor-fused network modules and a compiled Adam step, captured in the existing CUDA graph. On an A40 this measured 2.8 → 1.16 ms per update and 171 → about 407 steps/s per run at two runs per GPU, or 551 steps/s alone ([E068](../../../docs/experiment_logbook.md#e068)). The algorithm is unchanged; the numerics are not bit-identical to the eager path. Compilation adds about 15–80 s per (re)start. Without compile, two runs per GPU saturate the GPU: the update, not the simulator, is the bottleneck.

## Pausing

Cancel the queued continuations first, so that `afterany` does not restart the runs, then signal the batch shell only:

```bash
scancel <continuation ids>
scancel --signal=TERM --batch <jobid>     # trainers save a checkpoint, then exit (status stopped_by_signal)
```

Resume later by submitting a new chain on the same bundle (see Continuations). Before 2026-11-30 the sbatch wrapper forwarded SIGTERM to a wrapper shell instead of the trainer, so a pause killed the runs without saving them. They lost up to 250k steps back to their last periodic checkpoint ([E067](../../../docs/experiment_logbook.md#e067)).

## Monitoring

```bash
squeue -u $USER -r -o '%i %j %T %M %l %R'
tail -n 2 <root>/logs/run_*_<jobid>.log           # latest metrics row per run
cat <root>/*/status.json                           # running / paused_for_allocation / completed / failed
grep -h 'Run finished' <root>/logs/run_*.log      # per-run exit codes
```

Record job IDs, sizes and outcomes in the [experiment logbook](../../../docs/experiment_logbook.md).
