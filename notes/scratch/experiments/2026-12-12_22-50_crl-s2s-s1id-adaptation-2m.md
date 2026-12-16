# Sim2sim S1-ID adaptation to 2M target steps (baseline, h → actor + critic)

- **Date**: 2026-12-12 22:50 CST
- **Status**: done (12-14 02:31): 50 / 50 runs complete, none died or relaunched
- **Related**: the 200k adaptation runs [2026-12-11_00-13](2026-12-11_00-13_crl-s2s-s2-adaptation-200k.md) (same
  setup to 200k; S1-ID: LEFT rises, RIGHT falls in every arm)

## Question

Does continuing the S1-ID adaptation 10× longer (2M target steps instead of 200k) keep raising LEFT (adapted goals)
toward the specialist ceiling (96), and what happens to RIGHT (held out) and the source?

## Setup

Identical to the 200k S1-ID runs except the length (same command builder, `sim2sim_jobs.py --stage adapt`):

- Arms: baseline (no context) and h → actor + critic; seeds 0–4; the 5 S1-ID targets (`configs/crl/sim2sim/targets.json`)
  = 50 runs, each from the pretraining `final_policy` of its arm / seed and the same saved warm buffer
  (`runs/crl/s2s/warm/<arm>_s<seed>/warm_replay.npz`), `--seed 0` as before. Restarted from the pretrained checkpoints,
  not from the 200k checkpoints (the 200k runs' target replay was not saved).
- append_target, 1M FIFO, 2M target steps, 200k updates (1 per 10 target steps), 400 chunks of 5k steps / 500 updates.
- Evaluations at 5k, 10k, 20k, 30k, 50k, 75k, 100k, 150k, 200k, 300k, 500k, 750k, 1M, 1.5M, 2M (target LEFT / RIGHT,
  20 launches; source val_id).
- Checkpoints: latest at 20k, 200k, 1M, 2M and the best on LEFT in each window.
- Note: the 1M FIFO starts full of warm source rows; from 1M target steps on it holds target rows only (no source data
  left in the replay).
- Output `runs/crl/s2s/adapt_2m/s1_id/<arm>_s<seed>_s1_id_<i>/`; queue `runs/crl/s2s_queue_adapt_2m/`
  (stdout `runs/crl/s2s_queue_adapt_2m_stdout.log`).
- GPUs: midi-01 GPUs 1, 3 and midi-03 GPUs 0, 2, 3, up to 3 jobs per GPU. Estimate ~6 h per run, ~27 h in total.
- Code: `sim2sim_jobs.py` gained `--arms`, `--adapt-dir`, `--milestones`, evaluation points past 200k (only used when
  the budget exceeds 200k), and ignores another user's idle CUDA MPS daemon (~28 MiB on every midi-03 GPU) when
  deciding whether a GPU is free (a JAX test job ran fine next to it). Defaults reproduce the earlier queue.
- Check: the first 200k of each run should match the 200k runs closely (same seeds, chunks and evaluation seeds).

## Run log

- **22:42** queue started (50 runs).
- **00:50 (12-13)** 15 runs going (3 per GPU), none died. 105–108 / 400 chunks done for the first batch, about 7–8 h per run.
  Host RAM available: midi-01 209 GB, midi-03 120 GB. GPU memory peaks at 21.7 / 24 GB. 3.6 TB free on `/datastor2`.
  Check against the 200k runs: the before-evaluations are identical. The 20k and 200k evaluations differ by a few
  points (GPU non-determinism in training), e.g. baseline s0 target 0 at 200k: LEFT 85.7 / RIGHT 70.3 before vs 83.0 / 62.3 now.
- **02:50** 15 runs going, none died, 166–220 / 400 chunks done. Host RAM available: midi-01 191 GB, midi-03 144 GB. midi-03 GPU 1 is now idle (another user's job ended); not added to the queue.
- **04:51** 15 runs going, none died, 262–332 / 400 chunks done. Host RAM available: midi-01 199 GB, midi-03 142 GB; disk unchanged. midi-03 GPU 1 has been taken again by another user.
- **06:51** 13 runs done (06:06–06:45; ~7.3–7.9 h each). The queue started 9 more: the 3 on midi-01 run normally. The 6 on
  midi-03 (from 06:28 on) sit in NFS waits (`nfs_wait_bit_killable`, ~30 KB/s reads) with no `adapt.log` after up to
  23 min. midi-03's NFS client is in trouble: its root state-manager thread for the storage server is in D state, and
  swap there is 100 % used (by other users). The 2 older midi-03 jobs keep training (already in memory). Waiting ~25 min
  before acting. midi-01 is fine (RAM available 197 GB).
- First look at finished runs, LEFT / RIGHT / source hit10 % at 0 → 200k → 1M → 2M:
  - baseline: LEFT reaches 95–97 by 1M, the specialist ceiling. RIGHT keeps falling to 1M (e.g. 75 → 62 → 41) and
    partly recovers by 2M (58). Source falls steadily (91 → ~83 → ~78 → 49–84).
  - h → actor + critic (4 runs): LEFT rises to 76–81 at 1M and slips back to 65–79 at 2M. RIGHT falls to 1M and partly
    recovers at 2M. Source is flat or up (56 → 67).
- **07:14** The NFS stall on midi-03 cleared without intervention: all 6 midi-03 jobs started 06:28–06:45 are now training (lost ~20–25 min at startup). The job started there at 06:52 was still loading. 13 done, 15 running.
- **09:15** 15 done, 15 running, none died; all running jobs are training (65–169 / 400 chunks). Host RAM available: midi-01 193 GB, midi-03 126 GB.
- **11:15** 15 done, 15 running (162–281 / 400 chunks), none died. RAM available: midi-01 199 GB, midi-03 132 GB.
- **13:15** 15 done, 15 running (259–393 / 400 chunks), none died. RAM available: midi-01 196 GB, midi-03 132 GB.
- **15:15** 29 done, 15 running, 6 queued, none died. midi-03 NFS stall again: the 4 jobs started there 14:42–15:09 are still loading (env-worker subprocesses in `nfs_wait_bit_killable`); rechecking at ~15:55. RAM available: midi-01 212 GB, midi-03 141 GB.
- **15:55** The stall cleared again without intervention: the 4 midi-03 jobs are training (5–19 chunks). 30 done, 15 running, 5 queued.
- **17:56** 30 done, 15 running (98–244 / 400 chunks), 5 queued, none died. midi-03 GPU 0 is at 24.1 / 24.5 GB with 3 h → actor + critic jobs (8.6 + 8.6 + 6.9 GB, stable for 3 h); first time 3 of that arm share a GPU. RAM available: midi-01 212 GB, midi-03 129 GB.
- **19:56** 30 done, 15 running (197–357 / 400 chunks), 5 queued, none died. midi-03 GPU 0 unchanged at 24.1 GB. RAM available: midi-01 214 GB, midi-03 86 GB (other users' use rose).
- **21:56** 36 done, all 50 launched, 14 running, none died. The last 2 on midi-03 (started 21:27 / 21:36) are slow to start again (NFS) but have begun writing logs. RAM available: midi-01 217 GB, midi-03 145 GB.
- **23:57** 45 done, 5 running (140–312 / 400 chunks; faster now that fewer jobs share each GPU), none died. RAM available: midi-01 225 GB, midi-03 171 GB.
- **02:31 (12-14)** All 50 runs done (27.8 h in total). No job died or was relaunched; the midi-03 NFS stalls only delayed
  startups. Output 144 GB.

## Results

Plots: `runs/crl/s2s/plots/adapt_curves_s1_id_adapt_2m.png` / `.md` (hit10) and
`adapt_losses_s1_id_adapt_2m.png` / `.md` (losses). Both are made by the existing plot scripts with
`--settings s1_id --adapt-dir adapt_2m --budget 2000000`.

hit10 %, mean over 5 seeds (per seed: mean over its 5 targets), ± s.e. at 2M:

| arm | LEFT before → 200k → 1M → 2M | RIGHT before → 200k → 1M → 2M | source before → 200k → 1M → 2M |
|---|---|---|---|
| baseline | 78.9 → 89.8 → 96.7 → 95.2 ± 0.3 | 77.1 → 72.7 → 55.9 → 55.5 ± 2.9 | 88.8 → 86.6 → 79.9 → 73.5 ± 1.0 |
| h → actor + critic | 69.3 → 78.2 → 84.8 → 81.5 ± 2.7 | 65.0 → 52.1 → 32.1 → 46.4 ± 1.2 | 72.4 → 67.9 → 57.9 → 64.7 ± 1.9 |

Specialist ceiling: LEFT 96.2, RIGHT 94.6.

- **200k reproduces the earlier runs**: the 200k runs gave baseline 89.5 / 72.8 / 86.6 and h → actor + critic 77.9 / 51.2 / 67.9.
- **LEFT**:
  - Baseline reaches the specialist ceiling by 750k–1M (96.7) and stays there.
  - h → actor + critic peaks at 84.8 at 1M and falls back to 81.5 at 2M. It stays 11–15 points below baseline throughout.
- **RIGHT (held out)**:
  - Both arms fall steadily until 1M.
  - Baseline is flat after 1M (55.9 → 55.5).
  - h → actor + critic falls further (to 32.1) but recovers to 46.4 by 2M.
- **Source**:
  - Baseline holds about 86–88 until 300k, then falls fast between 500k and 1M (85 → 80) and on to 73.5 at 2M.
  - h → actor + critic falls to 57.9 at 1M, then recovers to 64.7.
- **Losses**:
  - Critic and actor loss fall steadily until about 600k.
  - They then rise to a peak exactly at 1M target steps and fall again after it. 1M is when the last warm source rows leave the 1M FIFO (the replay holds target data only from then on).
  - The source drop and the RIGHT drop happen over the same 500k–1M window.
  - Reading (not tested): the remaining source rows act as rehearsal and as harder negatives for the InfoNCE batch; losing them costs held-out and source performance and briefly raises the losses.
  - The h arm's encoder MSE falls throughout (0.047 → 0.028) with no bump at 1M.
- **Takeaway**: given enough target data, the baseline fully adapts on the trained goals but trades away about 20 points on RIGHT and 15 on the source; the context arm is worse on all three at every length.
