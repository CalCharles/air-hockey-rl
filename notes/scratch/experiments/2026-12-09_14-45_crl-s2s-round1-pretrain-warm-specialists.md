# Sim2sim round 1: ID-box CRL pretraining (5 seeds × 4 arms), warm buffers from the final checkpoint, and 15 per-target specialists

- **Date**: 2026-12-09 14:45 CST (20:45 UTC) queue start
- **Status**: done (queue finished 2026-12-10 23:17 CST)
- **Plan**: [2026-12-09_06-51](2026-12-09_06-51_crl-sim2sim-id-ood-noisy-scaling-plan.md) (round 1; adaptation on hold)
- **Run dirs**:
  - `runs/crl/s2s/pretrain/<arm>_s<seed>/`: train.log, tb/, best_policy*, final_policy*, final_eval.json, dr_sets.json
  - `runs/crl/s2s/warm/<arm>_s<seed>/`: warm_replay.npz, pretrain_eval.json, adapt.log
  - `runs/crl/s2s/specialists/<target>_s0/`
  - queue: `runs/crl/s2s_queue/{queue.log,state.json}`
  - summary: `runs/crl/s2s/{summary.md,plots/}`
  - smoke tests: `runs/crl/s2s_smoke/`
- **Configs**:
  - `configs/crl/sim2sim/targets.json` (partition, targets, noisy-sim probes)
  - `configs/crl/sim2sim_id/{base,baseline,ctx_critic,ctx_actor_critic,oracle_actor_critic}.yaml`
  - `configs/crl/sim2sim_spec/specialist.yaml`
- **Code**:
  - `scripts/goal_conditioned_rl/make_sim2sim_targets.py` (new): partition, targets, noisy-sim feasibility
  - `scripts/goal_conditioned_rl/sim2sim_jobs.py` (new): GPU-gated job queue over midi-01/02/03
  - `scripts/goal_conditioned_rl/summarize_s2s_round1.py` (new): tables and curve figures
  - `scripts/goal_conditioned_rl/train_jg0_dr.py`: sim2sim train / test curves incl. a noisy-sim eval pool, best +
    final checkpoints only, plateau early stop (`early_stop.min_delta`), `final_groups`, tensorboardX fallback
  - `scripts/goal_conditioned_rl/dr_params.py`: `DRSpace(extra_holdout=…)`
  - `scripts/goal_conditioned_rl/dr_feasibility.py`: `CRL_PROBE_SIM=noisy`
  - `scripts/goal_conditioned_rl/adapt_warm_jg0_dr.py`: `--fill-only`, held-out targets in its DRSpace, r_excl check
- **Env**: `.venv-jax` (on `/datastor2`) + `tensorboardX` 2.6.5 (the env has no torch)

## Question

Round 1 of the sim2sim programme builds everything adaptation will start from, plus the ceilings:
- 20 CRL policies pretrained with DR over the ID set (central 60 % of Box A);
- their warm buffers, filled from the **final** checkpoint (the one adaptation will use);
- one from-scratch specialist per target environment (5 per setting: S1-ID, S1-OOD, S2).

## Setup

**Partition and targets** (`make_sim2sim_targets.py`, seed 20261209; values in `targets.json`):
- **ID:** |u| ≤ 0.6 of Box A on every parameter.
- **s1_id:** 5 uniform ID points, clean sim.
- **s1_ood:** 5 points with k = 1, 1, 3, 3, 10 parameters in an outer 20 % band, the rest in the ID core.
  - s1_ood_0: puck_density.
  - s1_ood_1: puck_restitution.
  - s1_ood_2: pid_kp, paddle_damping, puck_density.
  - s1_ood_3: puck_damping, paddle_damping, puck_density.
  - s1_ood_4: all 10.
- **s2:** 5 uniform ID points, noisy sim.
- **Held out of training:** the s1_id and s2 targets are added to DRSpace's holdout points, so pretraining never samples
  within the exclusion radius of them. s1_ood is outside the training box by construction.

**Noisy-sim feasibility** (probes in the noisy sim: hist_len 4, puck noise, occlusions, action latency 2):

| | mobility, 8 steps (m) | mobility, 10 steps (m) | reach |
|---|---|---|---|
| nominal, clean sim | 0.160 | 0.197 | −0.936 |
| nominal, noisy sim | 0.088 | 0.130 | **−0.237** (fails ≤ −0.58) |
| ID box, worst of 1024 corners, noisy sim | — | 0.195 | −0.765 |
| 5 S2 targets, noisy sim | 0.16–0.26 | 0.23–0.27 | −0.93 to −0.94 |

- Every ID-box corner passes in the noisy sim, so every ID point does (the probes are monotone in each parameter).
- No S2 candidate was rejected.
- The nominal parameters (paddle damping 17, outside the ID box) fail the reach probe in the noisy sim.

**Pretraining** (`configs/crl/sim2sim_id/`):
- **Recipe:** the Box A recipe (jg0 all4 learner, batch 2048, 500 lanes, 2000 updates per 500k-step round, 1M FIFO
  replay, `matmul_precision: high`) with DR ranges = the ID box.
- **Early stopping** as Box A: no new best val_id for 12M steps, after 16M; cap 50M.
- **Every evaluation** (each 2M steps) logs:
  - val_id: 16 held-out ID sets, 1 launch; checkpoint selection;
  - train curve: `train_envs`, 16 fixed training-distribution sets (same across seeds and arms), 1 launch;
  - test curves: s1_id, s1_ood (clean) and s2 (noisy-sim pool, 4 workers), 2 launches each.
- **Saved:** best_policy and final_policy only.
- **Final eval:** test_id, train_envs, s1_id, s1_ood, s2 (2 launches), for both checkpoints.

**Warm buffers:**
- `adapt_warm_jg0_dr --checkpoint final_policy --fill-only --save-replay`: 1M rows (3 rounds × 500 lanes) of the
  frozen final policy over the training distribution.
- Then a sanity check: val_id (1 launch) and test_id (2 launches) at pretraining's seeds, to compare with pretraining's
  last eval and final eval.

**Specialists** (`configs/crl/sim2sim_spec/specialist.yaml`):
- **Training:** baseline CRL, same learner, dr.scale 1e-6 around the target's parameters (passed as sim_overrides). S2
  specialists run in the noisy sim.
- **Train curve:** val_id = 16 copies of the target environment, all 35 goals, every 1M steps.
- **Plateau stop:** at least 4M steps; then stop after 4M steps without a gain of more than 1 point. Each such gain
  restarts the window. Cap 40M.
- **Saved:** best + final.

**Queue** (`sim2sim_jobs.py`):
- 55 jobs: 20 pretraining, 20 fills (each after its run), 15 specialists.
- **Placement:** a GPU takes a job only if every process on it is ours, or it has no processes at ≤ 5 % utilisation and
  ≤ 100 MiB. At most 3 of our jobs per GPU. The host needs 1-min load + 16 ≤ cores.
- **Re-checked every 2 minutes.**
- **Failed jobs** are retried up to 3 times, with the old directory renamed `.fail<n>`.

## Smoke tests (`runs/crl/s2s_smoke/`)

- **Pretraining, h → critic and oracle → actor + critic** (80k steps, 40 lanes, midi-02 GPU 3):
  - every eval logged all five curves;
  - best_policy / final_policy (+ encoder) saved, no intermediate checkpoints;
  - final eval wrote all groups.
- **Warm fill from the smoke run's final_policy** (CPU, 1 round × 40 lanes):
  - buffer saved (165 MB);
  - sanity eval val_id hit10 24.64 % = pretraining's own val_id eval (24.64 %, same seeds, GPU vs CPU); test_id
    24.73 %.
  - The policy is untrained (floor ~25 %), so this checks the plumbing, not performance.
- **Noisy-sim specialist on s2_0** (CPU, 40 lanes; plateau rule shrunk to min 40k / patience 80k steps):
  - config has action_latency 2, hist_len 4, puck_noise true and the target's parameters;
  - the window started at the first eval (40k, 25.7 %), was not restarted at 80k (no gain > 1 point), and the run
    early-stopped at 120k;
  - best + final checkpoints only.
- **Incident:** the fill / specialist smoke tests were first launched on midi-02 GPU 3 after another user's job had
  started there. My status check printed the busy state, but it wasn't gating the launch. They were killed within
  ~30 s and rerun on CPU. The queue gates on the check.

## Run log

- **14:42** Queue started. No GPU was idle on any host until 15:12.
- **15:12–15:13** pretrain baseline / ctx_critic / ctx_actor_critic s0 → midi-01 GPU 1 (idle at launch).
- **15:26–15:27** pretrain oracle s0, baseline s1, ctx_critic s1 → midi-01 GPU 0.
  - Another user's job (8.9 GB) had started on that GPU at the same moment but had not allocated memory yet when the
    queue checked.
  - ctx_critic_s1 died of GPU out-of-memory; I killed oracle_s0 and baseline_s1 (5 min old) to leave the GPU.
  - All three requeued (directories `*.fail1`).
  - Fix: a GPU without our jobs must now be idle on two consecutive polls (~2 min apart) before a launch. The queue
    logs a warning when another user joins a GPU running our jobs.
- **17:44** Another user's job (2.5 GB) joined midi-01 GPU 1, next to our three 2.5-hour-old seed-0 runs (14.5–16.5M
  steps; GPU at 15.1 / 24.5 GB). Ours started on an idle GPU, so I'm letting them finish. The queue adds nothing more
  to that GPU while it is shared.

- **12-10 10:22–10:38** The three seed-0 warm fills ran on midi-02 GPU 3, the first GPU to pass the idle check since 15:12
  the day before.
- **12-10 10:40 / 12:25** Pretraining oracle s0, baseline s1 and ctx_critic s1 went to midi-02 GPU 3; ctx_actor_critic
  s1, oracle s1 and baseline s2 went to midi-02 GPU 1.
- **12-10 12:35** The kernel killed ctx_critic_s1 (11M steps, try 2) when midi-02's host RAM ran out. Another user held
  175 of 251 GB; our 6 jobs used 24 GB in total. Retried automatically (try 3).
  - Fix: the queue now launches only while the host has at least 40 GB of MemAvailable, budgeting 8 GB per launched
    job.
  - Retries were raised from 3 to 5, since host OOM is not our bug.
- **12-10 13:52–15:21** midi-01 GPUs 0–1 and midi-02 GPUs 1–3 came free. All 20 pretraining runs had started by
  15:18 (some as retries). The first specialist (s1_id_0) started at 15:21.
- **12-10 15:30** midi-02 ran out of host RAM again (another user grew from 176 to 191 GB). ctx_critic_s3,
  ctx_actor_critic_s3 and oracle_actor_critic_s3 died, ~4M steps in. Two appear in the kernel's OOM log; the third died
  silently at the same moment.
  - The queue was restarted with `--hosts midi-01 midi-03`: no new launches on midi-02.
  - Jobs already on midi-02 stay tracked; if they die, they are retried on the other hosts.
- **19:01 / 19:51 / 22:51** ctx_critic_s0, ctx_actor_critic_s0, baseline_s0 done. Once other users filled midi-01 GPU 1,
  baseline_s0 slowed to ~15 min per 500k-step round (from ~4.5).
- **12-10 17:52–20:42** All on midi-01: the seed-1/2/4 fills, the seed-3 context reruns (try 2; done 19:29 / 20:03 /
  20:42) and their fills; specialists s1_id_1–4 done (19:08–20:33); s1_ood_0–4 started 19:10–20:33.
- **12-10 20:50–23:17** Last fill done 20:50; s1_ood_0–4 done 21:03–22:13; s2_0–4 done 22:44–23:17. Queue: all jobs
  done 23:17. 50 jobs in all; the only failures were the GPU race and the midi-02 host-RAM kills above.

## Results

**Pretraining, seed 0** (hit10 %, final eval, 2 launches; test_id = 64 held-out ID sets, s1_* / s2 = the 5 targets):

| arm | stopped at | best at | checkpoint | test_id | train_envs | s1_id | s1_ood | s2 (noisy) |
|---|---|---|---|---|---|---|---|---|
| baseline | 30M | 18M | best | 91.0 | 87.8 | 81.4 | 75.1 | 29.4 |
| | | | final | 90.4 | 85.5 | 78.6 | 74.6 | 31.1 |
| h → critic | 18M | 6M | best | 86.5 | 85.0 | 75.7 | 69.1 | 33.7 |
| | | | final | 63.6 | 56.2 | 52.6 | 60.0 | 29.4 |
| h → actor + critic | 20M | 8M | best | 88.0 | 86.2 | 88.3 | 74.0 | 33.4 |
| | | | final | 56.7 | 54.9 | 58.3 | 42.9 | 27.4 |
| oracle → actor + critic | 18M | 6M | best | 84.0 | 81.8 | 86.3 | 74.6 | 37.7 |
| | | | final | 63.4 | 58.8 | 59.1 | 53.7 | 30.0 |

- **All three context arms (encoder and oracle) degrade after their best** (final 21–31 points below best on test_id). The baseline does not.
  Adaptation is planned from the final checkpoint, so for these arms it would start from a much weaker policy; one
  seed so far.
- **Warm fills, seed 0** (midi-02 GPU 3, 10:22–10:38, ~15 min each, 3 at once). Re-evaluating the final checkpoint
  gives test_id hit10 90.4 / 63.6 / 56.7 % for baseline / h → critic / h → actor + critic. That is identical to
  pretraining's final eval. val_id (1 launch) is within 3 points of pretraining's last eval. Buffers: 163 MB
  (baseline), 406 MB (context arms, which also store the context).
- **First specialist, s1_id_0** (midi-02 GPU 3, 15:21–16:51, 1.5 h).
  - val curve (16 copies of the target, every 1M steps): 26 → 51 → 75 → 85 → 86 → **94.8 (6M)** → 92 → 69 → 90 → 86.
    The plateau window restarted 5 times, the last at 6M; it stopped at 10M.
  - Final eval on 64 copies of the target: best 94.6 %, final 86.8 %.
  - The same target under the pretrained policies' final checkpoints: baseline 74–83 % (4 seeds), context arms
    40–64 %.
  - So the specialist ceiling is ~95 %, 12–20 points above the pretrained baseline.
**Pretraining, all 5 seeds** (done 12-10 20:42; hit10 %, mean ± s.e. over 5 seeds; full per-run table and the
sanity-check table in `runs/crl/s2s/summary.md`, curves in `runs/crl/s2s/plots/`):

| arm | checkpoint | test_id | train_envs | s1_id | s1_ood | s2 (noisy) |
|---|---|---|---|---|---|---|
| baseline | best | 92.4 ± 1.2 | 90.5 ± 1.8 | 84.5 ± 2.5 | 77.4 ± 1.2 | 35.5 ± 2.8 |
| | final | 88.9 ± 1.4 | 84.2 ± 1.5 | 77.9 ± 2.6 | 74.2 ± 1.0 | 30.9 ± 0.3 |
| h → critic | best | 87.0 ± 0.9 | 85.9 ± 1.5 | 79.8 ± 1.8 | 74.6 ± 2.3 | 37.5 ± 2.1 |
| | final | 70.0 ± 1.9 | 62.6 ± 2.0 | 56.9 ± 1.3 | 62.5 ± 1.1 | 29.0 ± 0.3 |
| h → actor + critic | best | 87.2 ± 1.4 | 85.1 ± 1.4 | 84.5 ± 1.9 | 72.9 ± 1.4 | 32.3 ± 1.4 |
| | final | 72.3 ± 4.9 | 67.2 ± 3.6 | 69.1 ± 4.5 | 59.5 ± 4.8 | 27.9 ± 0.2 |
| oracle → actor + critic | best | 83.5 ± 0.9 | 82.8 ± 1.4 | 81.5 ± 1.4 | 72.9 ± 1.4 | 36.3 ± 2.0 |
| | final | 63.7 ± 1.3 | 60.4 ± 1.7 | 59.4 ± 2.5 | 55.0 ± 0.8 | 30.5 ± 0.3 |

- **Best − final on test_id, per seed (points):** baseline 0.6 / 0.1 / 7.0 / −0.6 / 10.2; h → critic 22.9 / 16.3 /
  8.5 / 17.6 / 19.8; h → actor + critic 31.4 / 1.4 / 24.7 / 8.0 / 8.7; oracle 20.6 / 15.0 / 23.4 / 21.2 / 18.8.
  The seed-0 finding holds over 5 seeds: every context arm, oracle included, peaks early (best at 4–12M) and loses
  15–20 points by its final checkpoint on average; the baseline loses 3.5. train_envs drops as much as test_id, so it is
  instability, not overfitting to the training sets.
- **The baseline is the best arm at both checkpoints**; context, even the oracle, does not help ID or OOD
  generalisation here. The oracle is the lowest at best (83.5).
- **All 20 warm fills pass the sanity check** (last done 12-10 20:50) (fill test_id = pretraining final-eval test_id exactly; val_id within 3
  points).
- **S1-ID specialists, all 5** (best / final ckpt test_id hit10 on 64 copies of the target): s1_id_0 94.6 / 86.8,
  s1_id_1 98.3 / 96.0, s1_id_2 92.6 / 91.5, s1_id_3 96.3 / 84.4, s1_id_4 96.2 / 88.5. Best reached at 4–8M steps, runs
  stopped at 8–12M. Ceiling 93–98 % vs the pretrained baseline's 77.9 % (final) on the same targets.
- **S1-OOD specialists, all 5** (best / final, best at): s1_ood_0 (k = 1) 98.4 / 98.4, 16M; s1_ood_1 (k = 1) 98.9 /
  94.4, 8M; s1_ood_2 (k = 3) 89.4 / 90.4, 5M; s1_ood_3 (k = 3) 94.9 / 91.7, 9M; s1_ood_4 (k = 10) 100.0 / 94.3, 6M.
  The OOD targets are as learnable as the ID ones (89–100 %), against 74.2 % for the pretrained baseline's final
  checkpoint, so the s1_ood gap is a generalisation gap, not an infeasible target.
- **S2 specialists, all 5** (noisy sim; best / final, best at): s2_0 88.6 / 78.8, 9M; s2_1 70.7 / 72.1, 10M; s2_2
  64.6 / 38.8, 8M; s2_3 51.1 / 47.7, 4M; s2_4 78.9 / 70.1, 11M. The noisy-sim ceiling depends strongly on the target
  (51–89 %), but every specialist is far above the pretrained policies there (28–38 %). The val curves swing by ±10
  points between 1M evals (e.g. s2_3: 26 → 31 → 40 → 52 → 38 → 50 → 39 → 46), so the 4M plateau window may stop some
  noisy-sim runs early; s2_2 collapsed from 64.6 to 38.8 after its best.
- **A 10M pretraining cap would have lost almost nothing.** Re-selecting each run's best-val_id checkpoint among evals
  ≤ 10M gives the same checkpoint in 18 of 20 runs (baseline_s0's 18M best ties its 6M eval at 92.3). The two
  exceptions: baseline_s1 (14M; −4.6 val_id, −1.1 s1_id, 0 s1_ood, +2.9 s2) and oracle_s2 (12M; −3.9 val_id, +0.6
  s1_id, −6.9 s1_ood, +4.9 s2). Per-arm mean cost 0–1.4 points on every set. The curves' tails past ~20M average only
  1–2 seeds. Not yet adopted (pending the user's decision).
- **Source vs target before, LEFT / RIGHT goals** (`scripts/goal_conditioned_rl/plot_s2s_source_vs_target.py`;
  `runs/crl/s2s/plots/source_vs_target_{s1_id,s1_ood,s2}[_best].png` + tables `source_vs_target[_best].md`).
  Final checkpoint, baseline, hit10 L / R: source (train_envs) 81.2 / 85.2; S1-ID 71.5 / 83.3; S1-OOD 65.6 / 79.6;
  S2 18.8 / 39.5. The post-best decline hits the LEFT goals hardest: at the final checkpoint the context arms' source
  is 50–59 % on LEFT vs 65–70 % on RIGHT, while at best L ≈ R (82–90 %). In the noisy sim LEFT is about half of RIGHT
  for every arm and checkpoint (15–26 vs 38–45 %), so the goals to adapt on have the most headroom.
  The figures also carry the specialist ceiling (best checkpoint, mean ± s.e. over the 5 targets), L / R: S1-ID
  96.2 / 94.6, S1-OOD 95.2 / 97.0, S2 68.4 / 73.1.
- **Caveat (found 2026-12-11): the LEFT / RIGHT split above rests on 2 launch seeds.** Pretraining's evals use launch
  seeds 0–1 only, and those happen to favour the RIGHT goals: the oracle_s0 final checkpoint on s2_0 gives L / R
  26.7 / 53.3 % with those 2 launches but 24.0 / 19.7 % with 20 (details in
  [2026-12-11_00-13](2026-12-11_00-13_crl-s2s-s2-adaptation-200k.md)). Treat the round-1 RIGHT > LEFT gap as a
  launch-seed artifact; the 20-launch "before" evals of the adaptation runs replace it.
- **Each S1 / S2 setting has only 5 target environments** (2 launches × 35 goals = 350 episodes per policy); the OOD
  grading rests on 1–2 targets per k. test_id (64 environments) is the robust ID number.
- **S2 (noisy sim) is at 27–34 % for every arm and checkpoint**, against 75–91 % in the clean sim. The noisy-sim gap is
  large, as intended.

## Conclusion

- The no-context baseline is the best pretrained policy on every set and at both checkpoints. Context, the oracle
  included, does not help ID or OOD generalisation in this setup.
- Every context arm peaks at 4–12M and then loses 15–20 test_id points (train_envs drops as much): an instability,
  not overfitting. Adaptation from the final checkpoint would start these arms far below their best.
- Specialists set the per-target ceilings: 93–98 % (S1-ID), 89–100 % (S1-OOD), 51–89 % (S2), against the baseline's
  final-checkpoint 77.9 / 74.2 / ~31 %. The headroom for adaptation is ~15–25 points in the clean sim and ~20–55 in
  the noisy sim.
- All 20 warm buffers (from the final checkpoint) are in `runs/crl/s2s/warm/` and pass the sanity check.

## Next

- Adaptation study (plan section 5) once its open decisions are settled: storage, update rate past 200k.
