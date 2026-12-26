# Experiment logbook

Experiments run or analyzed in this repository, newest first. Each entry opens with a one-sentence finding, followed by the question, timing and status, setup, a representative plot where one is versioned, and links to the detailed write-up and the related agent task. Agent tasks are in the [agent logbook](agent_logbook.md). Maintenance rules are in [`AGENTS.md`](../AGENTS.md).

**Timezone.** Timestamps use America/Chicago with an explicit numeric offset (−05:00 until 2026-11-01, −06:00 after).

**Detailed write-ups.**

- New experiments put their long-form methods, analysis and tables in `docs/experiments/YYYY-MM-DD_HH-MM_<slug>.md`, linked from the entry.
- Experiments E001–E066 keep their original dated write-ups in [`notes/scratch/experiments/`](../notes/scratch/experiments/README.md). Those files are frozen history: corrections go into a new logbook entry or status update, not into the old file.

**Historical backfill (2026-11-27).** E001–E066 were backfilled from the 66 dated write-ups in `notes/scratch/experiments/` and their roll-up `INDEX.md`, which is now frozen. One entry per write-up, IDs assigned in file-name order.

- **Timestamps** are the file-name times (UTC by that convention) converted to America/Chicago. They are recording milestones, not measured run start or end times.
- **Summaries** paraphrase the write-up's title, recorded status and `INDEX.md` outcome.
- **Question** and **Setup** are copied from the write-up.
- **Plots:** only figures versioned in the repository are embedded. Most historical figures live in gitignored run directories on other machines and are not linked.
- Nothing was re-run for the backfill.

## Table of contents

- [E070 — Compare sparse and Gaussian potential rewards for FB puck aiming](#e070)
- [E069 — Full-history compiled FB from scratch to 50M steps](#e069)
- [E068 — Compiling the FB update speeds training 2.4× with no algorithmic change](#e068)
- [E067 — Online FB from scratch to 50M steps on the UT A40 cluster](#e067) (failed on home quota, relaunched 2026-11-28, paused 2026-11-30 at about 28–29.5M)
- [E066 — Rendered 300k-inference GIFs and resumed both 50M trainers](#e066)
- [E065 — Controlled comparison of rewards with 10k and 300k inference samples](#e065)
- [E064 — Trainers stopped and 300k reward-z inference completed](#e064)
- [E063 — Reward-inferred latents stabilize with 100k–300k replay samples](#e063)
- [E062 — Both FB 50M runs resumed on allocation 1159444](#e062)
- [E061 — Both FB models continue toward 50M steps with faster updates](#e061)
- [E060 — Frozen FB policies do not yet show reliable puck-goal aiming](#e060)
- [E059 — Train online FB with only current observations in the backward model](#e059)
- [E058 — Online FB real-plant training with W&B and periodic GIFs](#e058)
- [E057 — Online FB trains and reloads on the real-plant simulator](#e057)
- [E056 — New sim: the best recipe trained from scratch matches fine-tuning once it is trained to convergence with a 7000-step training cap](#e056)
- [E055 — Training sustained juggling on the new sim (real-plant proxy + 2-step action latency)](#e055)
- [E054 — Why the ceiling policies fail on the real robot: the sim paddle is ~2× too fast](#e054)
- [E053 — Retraining the sustained-juggling recipe on a sim without the top-edge velocity bug (Task 2)](#e053)
- [E052 — Strike shaping with edge-contact termination, 5 seeds (Task 1 follow-up)](#e052)
- [E051 — Slower strikes for more sustainable juggling (abandoned)](#e051)
- [E050 — Sustained juggling with hist4-like strikes instead of top-edge dribbling (Task 1)](#e050)
- [E049 — Juggling ceiling on the target sim, final recipe: memory + true-state critic + pre-tanh penalty survives 10,000 steps in 99 % of episodes](#e049)
- [E048 — Original-sensing juggling](#e048)
- [E047 — Clean juggling iteration 2 results](#e047)
- [E046 — Clean juggling iteration 1 results](#e046)
- [E045 — Bounded residual CQL comparison for sustained juggling](#e045)
- [E044 — Full-policy warm-start campaign for sustained juggling](#e044)
- [E043 — Scratch pilot for sustained juggling exposed failure-label and initialization issues](#e043)
- [E042 — Sim2sim: hist4 juggle policies under a newest-frame camera (queue removed)](#e042)
- [E041 — Data-recycling online fine-tune (4 trials × 20 episodes) on the puck-lag sim](#e041)
- [E040 — 10-episode online fine-tuning of the hist4 juggle policies on the puck-lag sim](#e040)
- [E039 — Sim2sim: the real camera's 120–150 ms puck lag, put into the sim](#e039)
- [E038 — State distribution of the real hist4 juggle rollouts vs the offset-sim replay buffers, and whether high-return real episodes are more sim-like](#e038)
- [E037 — Real camera frames: stale, in order, and unevenly spaced](#e037)
- [E036 — Real start states + the real 8-step zero-action hold, in sim](#e036)
- [E035 — Sim eval from the real-robot episode start states](#e035)
- [E034 — Sim2sim: does the real-robot puck-occlusion map hurt the hist4 juggle policies?](#e034)
- [E033 — Sources of sim-vs-real mismatch in the 2026-10-14 hist4 zero-shot real rollouts](#e033)
- [E032 — Sysid v2: the four fits compiled into one canonical sim config, and the four puck tasks retrained on it under sysid / wrong-sysid / DR (5-frame, long-history) / RMA with two randomization sets](#e032)
- [E031 — Paddle PID gains refit on the pooled lines / arcs + reversal-jerk sessions — the lines-only optimum overshoots reversals, the pooled optimum is promoted](#e031)
- [E030 — Offset (oblique) paddle–puck collisions replayed with the head-on sysid parameters — exit speed and angle errors, no fitting](#e030)
- [E029 — Real-vs-Box2D overlays of representative puck free-flight windows and wall bounces under the identified parameters](#e029)
- [E028 — RMA vs fair baselines: long-history TD3 control (same 50-step window, no privileged latent) and two more plain-DR seeds](#e028)
- [E027 — Paddle–puck restitution and mass ratio fitted jointly with CMA-ES on the scripted head-on collision session](#e027)
- [E026 — RMA (Rapid Motor Adaptation) baseline with TD3 on the canonical ±25 % physics DR — latent fit and policy performance](#e026)
- [E025 — TD3 + hindsight experience replay on the sparse puck-goal position / velocity tasks](#e025)
- [E024 — Paddle PID fit, qualitative: sim-vs-real overlays on the Box2D scene and per-trial errors](#e024)
- [E023 — Puck relative metric → final displacement error / distance travelled](#e023)
- [E022 — Paddle PID gains refit with CMA-ES on the scripted paddle-motion session (mass fixed, one trial per condition held out)](#e022)
- [E021 — Sysid pipeline: normalised metrics, exit-angle error and percentile validation of the searches](#e021)
- [E020 — Do Box2D paddle–puck collisions depend on the paddle / puck masses? (real weights: paddle 58 g, puck 13 g)](#e020)
- [E019 — Puck + wall system identification with a train / validation split on the mouse dataset](#e019)
- [E018 — Real-robot arcs swept a third of the table: the action is a velocity command, not a displacement](#e018)
- [E017 — Automatic trajectory segmentation (free fall / wall / paddle) — tool + 10-trajectory evaluation set](#e017)
- [E016 — Four-timestep PID-target smoothing (`hist_len: 4`) on the five canonical tasks — worse than `hist_len: 2` on every non-saturated task](#e016)
- [E015 — Five canonical tasks × {sysid, DR} under the 2026-09-04 recipe (q_weight_decay 0, single flat replay buffer, ×10 sparse rewards)](#e015)
- [E014 — Why `paddle_reach_position`, `paddle_reach_position_velocity` and `puck_velocity` collapse to a constant action under the canonical TD3 recipe, and what fixes it](#e014)
- [E013 — Sim TD3 trainer throughput: profile, re-engineering, old-vs-new sweep over 5 tasks × {DR, no-DR}](#e013)
- [E012 — Can a 2-primitive exploration subset match the canonical 4-primitive DR recipe?](#e012)
- [E011 — Full-network fine-tuning vs CQL-augmented full-FT on warp075_p30 (sim2sim)](#e011)
- [E010 — Zero-shot sim2real ablation extension (500k → 700k) + new `no_obs_delay_randomization`](#e010)
- [E009 — 12-hour CQL recipe campaign on `warp075_p30`-family targets](#e009)
- [E008 — Residual-RL recipes on the new canonical sim2sim target (`warp075_p30`)](#e008)
- [E007 — Sim2sim target redesign: warp-based perturbation for trainable + mismatched env](#e007)
- [E006 — CQL sweep on residual fine-tune (post-Polyak-fix collapse rescue, attempt #2)](#e006)
- [E005 — TD3+BC sweep on residual fine-tune (post-Polyak-fix collapse rescue)](#e005)
- [E004 — Sim2sim puck-observation sine y-warp — implementation, no rollouts yet](#e004)
- [E003 — Post-Polyak-fix rerun: which v25–v30 paddle50 residual findings survive a working bootstrap?](#e003)
- [E002 — Zero-shot sim-to-real ablation sweep (paper §Ablations:zeroshot)](#e002)
- [E001 — Retrain hist2_motion0 on the latest collision-randomization sim](#e001)

<a id="e070"></a>

## E070 — 2026-11-30 22:41:30 -06:00 — Compare sparse and Gaussian potential rewards for FB puck aiming

On 15,300 paired rollouts, sparse inferred goals beat Gaussian transition potentials on all three models, while the juggling latent had the highest mean hit rate.

**Question:** Can frozen full-history FB models aim the puck at a 5×5 grid of points in the upper half, and which of the two inferred rewards works better?

**Timing and status:** CPU run on slurm-node-001. The process started at 22:32:04 and wrote the completed summary at 22:41:30 America/Chicago on 2026-11-30. No Slurm training job was submitted for this evaluation.

**Setup:** Latest paused full-history checkpoints from [E067](#e067) at 29.25M, 29.50M and 27.75M steps. Infer one latent per checkpoint, reward and target from 300,000 paired replay transitions. Compare a 5 cm sparse target reward and standalone signed Gaussian potential difference with 5 cm bandwidth. Evaluate on the same 100 stratified full initial states. Count only true end-of-step puck positions after first paddle contact. Use the fixed juggling latent as a paired control.

**Results:** Post-contact hit rates at 5 cm and 10 cm were 13.99% / 23.01% for sparse, 2.89% / 4.52% for potential and 17.27% / 27.43% for juggling. The sparse advantage over potential at 5 cm was 11.09 points, with a paired 95% interval of 10.08 to 12.07 points over starts.

![Five-centimeter hit-rate grids by training seed for juggling, sparse rewards and Gaussian transition potentials](assets/experiments/E070/success_heatmaps.png)

The heatmaps show per-target hit rates on the same 100 starts, with far-edge targets at the top of each panel.

**Interpretation and limits:** Sparse improved the two farthest rows on average, but its 5 cm hit rate at the assigned cell was close to its average hit rate at other cells. The experiment provides little evidence of reliable target selection. Goal inference uses delayed and noisy replay observations, and discrete-time scoring can miss crossings between steps. Uncertainty covers starts conditional on these three frozen checkpoints and 25 targets.

**Artifacts and reproduction:** [Detailed methods, per-seed results and reproduction command](experiments/2026-11-30_22-32_fb-puck-goal-reward-comparison.md). Complete rollout records and latents are in `/datastor2/mrudolph/air-hockey-rl-runs/fb/puck_goal_rewards_20261130/`.

**Related task:** [A029](agent_logbook.md#a029).

<a id="e069"></a>

## E069 — 2026-11-30 15:08:05 -06:00 — Full-history compiled FB from scratch to 50M steps

Submitted two from-scratch full-history FB runs to 50M steps with the compiled learner and nominal real-plant dynamics.

**Question:** How well do two fresh full-history policies learn and evaluate using the compiled FB update through 50M steps?

**Timing and status:** Submitted at the heading time. Both tasks were pending on priority at the first queue check.

**Setup:** Seeds 0 and 1, `fb_scratch_full_50M.yaml` with `compile_update: true`, domain randomization off, and two control steps of action latency. Each seed gets one A40 for up to 40 h in `mll`, with 4 CPUs and 12 GB RAM. Evaluation and checkpoint cadence is 250k steps.

**Results and plot:** No results or plot yet. Training was queued when recorded.

**Interpretation and limits:** The previous compiled benchmark measured 551 steps/s on one A40, about 25 h for 50M steps at that rate. Campaign throughput will depend on steady-state training, evaluation and storage overhead.

**Artifacts and reproduction:** Array `139269`, tasks `_0` and `_1`. Config snapshots, manifest and trainer commands are under `/datastor2/mrudolph/air-hockey-rl-runs/fb/full_compiled_20261130/`.

**Related task:** [A028](agent_logbook.md#a028).

<a id="e068"></a>

## E068 — 2026-11-30 13:35:00 −06:00 — Compiling the FB update speeds training 2.4× with no algorithmic change

Running the unchanged FB update through `torch.compile` (`compile_update: true`) raised throughput on an A40 from 171 to about 407 steps/s per run with two runs per GPU, and from 294 to 551 with one. The bottleneck was the GPU update, not the simulator.

**Question:** The from-scratch runs of [E067](#e067) were taking about 3.4 days to reach 50M steps. Can they be sped up without changing the algorithm: a different torch backend or compilation, a faster simulator, or parallelism?

**Timing and status:** 2026-11-30, about 12:50–13:30 −06:00, on the interactive A40 (allocation 134483, slurm-node-005). **Completed.** The training runs themselves were paused for this study ([E067](#e067)).

**Setup:**

- **Component profile.** `fb_scratch_full_50M.yaml` per environment step, with the CUDA-graph update: `env.step` 0.32 ms, CPU actor 0.24 ms, all collection 0.62 ms, **graph-replayed update 2.77 ms**.
- **Kernel count.** One update launches 465 small kernels, and **43 % of its GPU time is the three fused-Adam steps** (`_fused_adam_`, about 0.42 ms each for 87k–351k parameters). On this A40 that kernel costs a flat ~0.9 ms per eager call whatever the tensor size.
- **Why two runs per GPU were slow.** Two runs per GPU saturate the GPU (2 × 2.8 ms per step), which is why the cluster ran at about 167 steps/s. The earlier "3 % GPU utilization" reading in [A023](agent_logbook.md#a023) was taken during random-action warmup.
- **Update time per variant**, inside the CUDA graph, on the real 29.25M checkpoint with its 1M replay buffer:

  | Variant | ms per update |
  |---|---|
  | fused Adam (current) | 2.77 |
  | foreach Adam | 2.06 |
  | `torch.compile` of the Adam step only | 1.75 |
  | compiled modules only (`max-autotune-no-cudagraphs`, fused Adam kept) | 2.31 |
  | **compiled modules + compiled Adam** | **1.16** |

  Compiling the whole update in one `torch.compile` call failed: one Inductor pattern-matcher error, then "CUDAGeneratorImpl::current_seed during CUDA graph capture".
- **End-to-end benchmark.** Resumed the real checkpoints (`full_s0` at 29.25M, `current_s0` at 28.25M) for 300 s per configuration, without W&B. Steady-state rate taken from the second half of the log rows, so compile time is excluded.

**Results:**

| Configuration | Eager (fused Adam) | `compile_update: true` | Speed-up |
|---|---|---|---|
| 1 run per GPU | 294 steps/s | 551 steps/s | 1.9× |
| 2 runs per GPU, per run | 171 steps/s | 409 / 404 steps/s | 2.4× |
| 2 runs per GPU, GPU total | 342 steps/s | 813 steps/s | 2.4× |

![Steady-state steps per second per run on one A40, eager vs compiled update, with one and two runs per GPU](assets/experiments/E068/throughput.png)

The plot shows per-run throughput for each configuration. The compiled update more than doubles throughput when two runs share a GPU, the current cluster setup.

**Interpretation and limits:**

- **Same algorithm.** Losses, optimizers, hyperparameters, the CUDA-graph structure and the 64-step collection blocks are unchanged. Numerics differ at float-rounding level: the first five FB losses agree to 4–5 significant figures, and the new unit test matches eager parameters to `atol 1e-4` after 3 updates. Random ops inside compiled modules draw from Inductor's RNG stream, so runs are not bit-reproducible against the eager path. Over the 300 s benchmark windows, FB losses stayed in the same range for both paths (about 125–245). That is a sanity check, not a learning-curve comparison.
- **Pitfall, fixed in code.** A checkpoint written by the fused path restores `fused=True` into the Adam param groups. The first end-to-end compiled run therefore got only 337 / 205 steps/s. `FastFBUpdate(compile=True)` now clears the flag, and a test covers it.
- **Simulator.** Its cost is spread across small Python and numpy calls, with no single hotspot. At 0.32 ms of the 1.8 ms step, a rewrite would save at most about 15 %, and would mean editing `airhockey/`, which is kept unchanged.
- **Not tried, because they change the algorithm or the data stream:**
  - Overlapping collection with the GPU update would add a block of actor staleness.
  - Several environments per run would change the data distribution.
- **Compile cost.** About 15–80 s per (re)start, and needs Triton.

**Artifacts and reproduction:** Code in `scripts/fb/fast_update.py` (`compile=`) and the trainer flag `--compile-update`. Test `test_compiled_graph_update_matches_eager` in `scripts/fb/tests/test_fast_training.py`. Benchmark scripts are kept in the session scratchpad only and are not versioned. The method is in [`fb-ut-slurm.md`](../notes/docs/training/fb-ut-slurm.md#speed).

**Related task:** [A025](agent_logbook.md#a025).

<a id="e067"></a>

## E067 — 2026-11-27 15:16:59 −06:00 — Online FB from scratch to 50M steps on the UT A40 cluster

Six from-scratch online FB runs (full and current-observation backward model × seeds 0–2) were launched toward 50M steps as Slurm array 134498, with two chained continuations; they are **running**.

> **Status update 2026-11-28 10:40 −06:00: failed, then relaunched.** All three array tasks of 134498 **failed** between 17:19:49 and 17:22:15 −06:00 on 2026-11-27, about 2 h 03 min to 2 h 05 min in. The runs had reached 1.25M–1.27M steps at about 170 steps/s (`full_s2` saved last at 1.0M). Every run's `status.json` reads `[Errno 122] Disk quota exceeded`: the bundle sat in home, which has a quota of about 20 GB, and the six runs (about 6.6 GB together) filled what was left. Continuations 134499 and 134500 started at once and failed within 10–22 s, because their log `mkdir` hit the same full quota. Every finished checkpoint was intact, with all files and a `COMPLETE` marker. Only `full_s2` left a half-written `.saving_*` folder, which was deleted. The bundle was moved to `/datastor2/mrudolph/air-hockey-rl-runs/fb/scratch_20261127/` (no quota). Its file list and sizes were checked against the original before home was replaced with a symlink. `tasks.txt` now points at `/datastor2` (the original is kept as `tasks.home_20261127.txt`). A new chain was submitted at about 10:33 −06:00 with `resubmit_20261128.sh`: array **135241** (3-day limit, then pending on priority), then **135242** and **135243** (`afterany`, 1-day limit each). Five runs resume from their 1.25M checkpoint and `full_s2` from 1.0M. About 48.8M steps remain, roughly 80 h at 170 steps/s, so the runs should finish around 2026-12-01/02 once the array starts. Each resume opens a new W&B run under the same name. The sections below describe the original launch. See [A024](agent_logbook.md#a024).

> **Status update 2026-11-30 13:45 −06:00: rollouts at the pause.** These are the evaluation rollouts each run recorded at its last checkpoint before the pause. 10 episodes per task; juggle return, then touch and reach success rate:
>
> | Run | Step | Juggle return | Touch success | Reach success |
> |---|---|---|---|---|
> | full s0 | 29.25M | 33.6 | 1.0 | 0.4 |
> | full s1 | 29.50M | 66.3 | 1.0 | 0.7 |
> | full s2 | 27.75M | 79.1 | 0.9 | 0.7 |
> | current s0 | 28.25M | 27.6 | 1.0 | 0.5 |
> | current s1 | 29.25M | 17.5 | 1.0 | 0.2 |
> | current s2 | 29.25M | 18.8 | 0.4 | 0.4 |
>
> The full-history backward model is ahead on juggling in all three seeds (33.6–79.1 vs 17.5–27.6). Touch is mostly solved by both models. Reach is weak for both.
>
> ![full s1 at 29.5M steps, juggle rollout (episode 0)](assets/experiments/E067/full_s1_29.5M_juggle.webp) ![full s1 at 29.5M steps, touch rollout](assets/experiments/E067/full_s1_29.5M_touch.webp) ![full s1 at 29.5M steps, reach rollout](assets/experiments/E067/full_s1_29.5M_reach.webp) ![current s0 at 28.25M steps, juggle rollout](assets/experiments/E067/current_s0_28.25M_juggle.webp)
>
> The clips show the best full-model seed (s1) on juggle, touch and reach, and a current-model seed (s0) on juggle for comparison. They are re-encoded to WebP from the trainer's evaluation GIFs (`<run>/gifs/step_*/<task>_ep00.gif` in the bundle). All 36 clips (6 runs × 3 tasks × 2 episodes) were converted the same way for viewing, but only these four are versioned.

> **Status update 2026-11-30 12:40 −06:00: paused at the user's request ("taking too long").** Continuations 135242 and 135243 were cancelled. Array 135241 was sent `scancel --signal=TERM --full` after 1 day 22 h. A bug in `fb_array.sbatch` delivered the signal to the bash wrapper rather than the trainer, so the batch script exited at once, Slurm killed the trainers, and **no pause checkpoint was saved**. The `status.json` files still read `running`. Each run lost the steps since its last periodic checkpoint. Logged step at the kill → resumable checkpoint: full s0 29.33M → 29.25M, full s1 29.53M → 29.50M, full s2 27.88M → 27.75M, current s0 28.32M → 28.25M, current s1 29.42M → 29.25M, current s2 29.49M → 29.25M. All checkpoints are intact. The wrapper now `exec`s the trainer; the signal path was tested locally with a stub trainer that saves on SIGTERM. Resume by submitting a new chain on the bundle. About 21M steps remain per run.

> **Status update 2026-11-29 18:00 −06:00: running, about 35 % done.** Array 135241 has been running for 27.6 h. All six runs are `running`, with no errors in the logs. Steps and throughput: full s0/s1/s2 at 18.03M / 18.18M / 17.07M, current s0/s1/s2 at 17.43M / 18.05M / 18.09M. The pair on slurm-node-002 and current s2 run at about 169–170 steps/s; the slurm-node-003 pair (full s2, current s0) runs at about 162. Latest checkpoint evaluations (10 episodes per task, so noisy; juggle return / touch success / reach success):
>
> | Run | Step | Juggle return | Touch success | Reach success |
> |---|---|---|---|---|
> | full s0 | 18.0M | 47.2 | 0.9 | 0.6 |
> | full s1 | 18.0M | 97.2 | 1.0 | 0.9 |
> | full s2 | 17.0M | 69.9 | 0.9 | 0.9 |
> | current s0 | 17.25M | 24.4 | 0.2 | 0.9 |
> | current s1 | 18.0M | 49.8 | 1.0 | 0.5 |
> | current s2 | 18.0M | 21.3 | 1.0 | 0.4 |
>
> At 3 days, 135241 should stop at about 44–46M steps (about 2026-12-01 14:20 −06:00). Continuation 135242 then needs about 8–12 h, if it gets a GPU promptly. These are interim numbers, not a comparison: wait for the final evaluations before comparing the full and current models.

> **Status update 2026-11-28 15:00 −06:00: running.** Array 135241 started at about 14:22 −06:00 on slurm-node-002 (tasks 0 and 1) and slurm-node-003 (task 2). All six runs logged `resume/start_step` 1,250,000 (`full_s2`: 1,000,000), with a replay of 1,000,000 transitions and no refill. Each run trains at 161–170 steps/s. After 37 min the runs had reached 1.59M–1.61M steps (`full_s2`: 1.35M), with no errors. Peak memory for one array task (two runs, full 1M buffers) was 3.9 GB by `sstat`, well under the 16 GB requested.

**Question:** Do the full-history and current-observation FB models learn useful juggle / touch / reach skills from scratch over 50M reward-free steps, and how consistent are they across seeds? The earlier runs were single-seed, warm-started from 1M checkpoints, and run on Vista ([E061](#e061), [E066](#e066)).

**Timing and status:** Submitted 2026-11-27 15:16:59 −06:00. All three array tasks started within a minute, and all six runs logged finite metrics at 10k steps. **Running.** Expected finish: about 83 h of training at the pilot throughput, so roughly 2026-12-01, depending on queue time for the continuation.

**Setup:**

- Configs `configs/fb/fb_scratch_{full,current}_50M.yaml`: the 50M continuation settings without a warm start. Real-plant sim with 2-step action latency, batch 256, one update per step, z = 50, discount 0.975, 300k inference samples, evaluation and checkpoints every 250k steps, W&B and GIFs.
- Seeds 0, 1, 2. Two runs share each A40 (4 CPU / 16 GB per array task).
- Array 134498: 3 tasks, 3-day limit, on slurm-node-006 / 005 / 001.
- Continuations 134499 and 134500: `afterany`, 1-day limit each, resuming from the trainer's pre-deadline checkpoints.
- Pilot (interactive, 30k steps, two runs on one A40): 167–168 steps/s per run, about 0.87 core per run, 3 % GPU utilization.
- Smoke test of the exact sbatch path (jobs 134495 → 134496): the trainer paused at end − 5 min with a checkpoint at 30,064 steps, and the continuation resumed with full replay (no refill) and completed at 40,000 steps, exit 0 for both runs.

**Results:** None yet. W&B runs:

| Run | W&B |
|---|---|
| full, seed 0 | [aarl3i9b](https://wandb.ai/maxrudolph/air-hockey-fb/runs/aarl3i9b) |
| full, seed 1 | [5w99ae65](https://wandb.ai/maxrudolph/air-hockey-fb/runs/5w99ae65) |
| full, seed 2 | [hi83u5tu](https://wandb.ai/maxrudolph/air-hockey-fb/runs/hi83u5tu) |
| current, seed 0 | [9hf4pxue](https://wandb.ai/maxrudolph/air-hockey-fb/runs/9hf4pxue) |
| current, seed 1 | [nuuf6nii](https://wandb.ai/maxrudolph/air-hockey-fb/runs/nuuf6nii) |
| current, seed 2 | [0jd9pt9p](https://wandb.ai/maxrudolph/air-hockey-fb/runs/0jd9pt9p) |

No plot yet: the runs have only just started. When they finish, add a representative evaluation-return plot under `docs/assets/experiments/E067/` together with a dated status update.

**Interpretation and limits:** Nothing to interpret yet. Each continuation opens a new W&B run with the same name. Checkpoint evaluations use 10 episodes per task.

**Artifacts and reproduction:**

- Bundle `/u/mrudolph/air-hockey-rl-runs/fb/scratch_20261127/` (moved on 2026-11-28 to `/datastor2/mrudolph/air-hockey-rl-runs/fb/scratch_20261127/`; symlinked as `runs/fb/scratch_20261127`, gitignored): `manifest.json` records git HEAD `903926f` plus the then-uncommitted launcher files, alongside `tasks.txt`, `submit.sh`, `submitted.json`, `logs/`, and per-run directories `{full,current}_s{0,1,2}/`.
- Reproduce with the command in [`fb-ut-slurm.md`](../notes/docs/training/fb-ut-slurm.md#launch).

**Related tasks:** [A023](agent_logbook.md#a023) (launch), [A024](agent_logbook.md#a024) (quota failure and relaunch).

<a id="e066"></a>

## E066 — 2026-11-23 10:31:00 -06:00 — Rendered 300k-inference GIFs and resumed both 50M trainers

Twelve fixed-seed GIFs were rendered from the saved 300k latents and both FB 50M trainers were resumed with 300k inference loaded.

**Question:** Visualize performance with saved 300k reward-inferred latents and continue training.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-23 16:31 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight (training); GIF generation done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/reward_inference_300k_20261123/{full,current}/gifs/`, `runs/fb/realplant_{full,current}_50M`
- Configs: `runs/fb/slurm/50m_continuation/{full,current}.yaml`

![FB full-history model juggling with a 300k-sample reward latent](assets/fb-300k/full_juggle_ep00.gif)

One of the 12 fixed-seed gallery GIFs (full model, juggle task, episode 0) rendered with deterministic actions.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-23_16-31_fb-300k-gifs-resume.md).

**Related task:** [A020](agent_logbook.md#a020).

<a id="e065"></a>

## E065 — 2026-11-23 10:28:00 -06:00 — Controlled comparison of rewards with 10k and 300k inference samples

With identical seeds, 300k-sample inference improved full-model returns on all three tasks, while the current-observation model gained on juggle and lost on touch.

**Question:** Does increasing reward-z inference samples improve task returns at the same checkpoint?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-23 16:28 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/reward_inference_300k_20261123`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-23_16-28_fb-10k-vs-300k-rewards.md).

**Related task:** [A019](agent_logbook.md#a019).

<a id="e064"></a>

## E064 — 2026-11-23 10:22:00 -06:00 — Trainers stopped and 300k reward-z inference completed

Both FB trainers were stopped near 30M steps and 300k-sample reward inference gave juggle returns of 65.3 (full) and 22.2 (current).

**Question:** Apply the user's request to stop current training and actually perform reward-z inference with 300k samples now.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-23 16:22 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/reward_inference_300k_20261123/{full,current}`
- Configs: checkpoint arguments, overriding inference_samples=300000 and device=cpu

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-23_16-22_fb-300k-inference.md).

**Related task:** [A018](agent_logbook.md#a018).

<a id="e063"></a>

## E063 — 2026-11-22 17:41:00 -06:00 — Reward-inferred latents stabilize with 100k–300k replay samples

Reward-inferred FB latents stabilise with 100k (< 5° p95 error) to 300k (< 2°) replay samples across juggle, touch and reach in both models.

**Question:** How many replay samples are needed for a stable reward-inferred latent at a fixed model?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-22 23:41 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/z_convergence_20261122/{full,current}` (frozen policy and replay)
- Configs: original run arguments preserved in each snapshot `run.json`

![Angular error of reward-inferred FB latents versus replay sample count](../notes/scratch/experiments/2026-11-22_23-41_fb-z-convergence-assets/convergence.png)

95th-percentile angular error of the inferred z against the full-buffer z as the number of replay samples grows, per task and model (30 repeats).

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-22_23-41_fb-z-convergence.md).

**Related task:** [A014](agent_logbook.md#a014).

<a id="e062"></a>

## E062 — 2026-11-22 16:57:00 -06:00 — Both FB 50M runs resumed on allocation 1159444

Both FB 50M runs were resumed on allocation 1159444 with full replay restored and verified advancing past 7.96M / 8.02M steps.

**Question:** Resume the two paused 50M-target runs inside the existing allocation requested by the user, and verify actual training progress.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-22 22:57 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/realplant_full_50M`, `runs/fb/realplant_current_50M`
- Configs: `runs/fb/slurm/50m_continuation/full.yaml`, `runs/fb/slurm/50m_continuation/current.yaml`
- Follows: [initial continuation](../notes/scratch/experiments/2026-11-22_07-21_fb-50m-continuation.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-22_22-57_fb-50m-resume-1159444.md).

**Related experiments:** [E061](#e061).

**Related task:** [A013](agent_logbook.md#a013).

<a id="e061"></a>

## E061 — 2026-11-22 01:21:00 -06:00 — Both FB models continue toward 50M steps with faster updates

Both 1M-step FB models were resumed toward 50M steps with CUDA-graph updates, running at about 360 steps/s each concurrently.

**Question:** Does substantially more reward-free FB experience improve the weak puck-goal results? Continue both 1M models to 50M cumulative interactions, retaining their architectures and objectives while making the budget feasible.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-22 07:21 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/realplant_full_50M`, `runs/fb/realplant_current_50M`
- Configs: `configs/fb/fb_50M_full.yaml`, `configs/fb/fb_50M_current.yaml`
- Node / allocation: c620-022, Slurm 1154576
- PIDs at launch: full 1566382, current 1566383
- W&B full: https://forge.coreweave.com/wandb/maxrudolph/air-hockey-fb/runs/vmurui9i
- W&B current: https://forge.coreweave.com/wandb/maxrudolph/air-hockey-fb/runs/fahl79s8

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-22_07-21_fb-50m-continuation.md).

**Related task:** [A011](agent_logbook.md#a011).

<a id="e060"></a>

## E060 — 2026-11-21 20:49:00 -06:00 — Frozen FB policies do not yet show reliable puck-goal aiming

Frozen FB policies did not aim reliably at puck goals: the full-history model reached 13.4 % on a 5×5 goal grid versus 22.8 % for a juggling control.

**Question:** Can reward-inferred goal latents cause the FB actor to hit the puck into a requested upper-half region, beyond incidental visits from juggling?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-22 02:49 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/puck_grid_true_state_20261122`
- Checkpoints: full-history final 1M; full-history 50k; current-only backward 50k
- Protocol: [FB puck-grid evaluation](../notes/scratch/experiments/../../docs/training/fb-puck-grid.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-22_02-49_fb-puck-goal-grid.md).

**Related task:** [A011](agent_logbook.md#a011).

<a id="e059"></a>

## E059 — 2026-11-21 20:33:00 -06:00 — Train online FB with only current observations in the backward model

A one-million-step FB comparison with a current-observation-only backward model was launched after nine tests and checkpoint smoke passed.

**Question:** Does restricting B to the current observed paddle and puck improve task inference, compared with B seeing the full history and previous action?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-22 02:33 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/realplant_current_backward_seed0_20261122`
- Configs: `configs/fb/fb_online_realplant_current_backward.yaml`
- Code commit: `bbbdac9` on `fb`
- Node / allocation / PID: `c620-022.vista.tacc.utexas.edu` / 1154576 / 1552490
- W&B: https://forge.coreweave.com/wandb/maxrudolph/air-hockey-fb/runs/i4hou14q

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-22_02-33_fb-current-backward-training.md).

**Related experiments:** [E058](#e058).

**Related task:** [A010](agent_logbook.md#a010).

<a id="e058"></a>

## E058 — 2026-11-21 16:28:00 -06:00 — Online FB real-plant training with W&B and periodic GIFs

A one-million-step online FB run (seed 0) was launched on a GH200 with W&B, periodic GIFs and checkpoints.

**Question:** Does reward-free online FB develop useful juggling, contact and position-reaching skills on the real-plant proxy? This run begins testing the full-budget recipe.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-21 22:28 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/realplant_seed0_20261121`
- Configs: `configs/fb/fb_online_realplant.yaml`
- Training code commit: `77ee92e` on branch `fb`
- Node / allocation: `c620-022.vista.tacc.utexas.edu`, SLURM 1154576
- PID at launch: 1543329
- W&B: https://forge.coreweave.com/wandb/maxrudolph/air-hockey-fb/runs/lpdyb9si

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-21_22-28_fb-online-realplant-training.md).

**Related task:** [A009](agent_logbook.md#a009).

<a id="e057"></a>

## E057 — 2026-11-21 16:22:00 -06:00 — Online FB trains and reloads on the real-plant simulator

Online forward-backward (FB) training passed six CPU/CUDA tests and a 1,000-step real-plant run with checkpoint reload; convergence was untested.

**Question:** Can the local Metamotivo FB agent train from online simulator interaction with no dataset, then infer juggling, contact and paddle-position tasks?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-21 22:22 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/fb/smoke_realplant`
- Configs: `configs/fb/fb_online_realplant.yaml`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-21_22-22_fb-online-realplant-smoke.md).

**Related task:** [A009](agent_logbook.md#a009).

<a id="e056"></a>

## E056 — 2026-11-03 02:19:00 -06:00 — New sim: the best recipe trained from scratch matches fine-tuning once it is trained to convergence with a 7000-step training cap

Trained from scratch to convergence with a 7000-step cap plus SWA, the best recipe reached 10,000 steps in 94.0 ± 1.5 % of episodes, matching fine-tuning.

**Question:** Can the best recipe be trained directly on the new sim from scratch, without warm-starting from an old-sim checkpoint? The hypothesis was that the earlier from-scratch runs failed because they were not trained to convergence: they ran 3M steps, and only 2 of 3 runs juggled, the best at 55 % reach 10k. The plan was to raise the training episode cap by +5k until performance matches.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-11-03 08:19 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Follows: `2026-10-31_13-50_new-sim-best-source-5-seed-check.md` (named by the writeup but never committed) (fine-tuned best recipe, 87.4 ± 4.5 % reach 10k over 5 seeds), [2026-10-31_02-00](../notes/scratch/experiments/2026-10-31_02-00_new-sim-retraining-and-finetuning.md) (earlier 3M-step from-scratch screen)
- Run dirs: `runs/ceiling/scratch_newsim/` (runs, `summary.md`, `orchestrator.log`, `orchestrator_state.json`, `tools/`), SWA policies `runs/analysis/swa/scratch_newsim__*`, evals `runs/analysis/new_sim_eval/scratch_newsim__*`, GIF `runs/ceiling/scratch_newsim/gifs/cap7000_swa_seeds_side_by_side.gif`
- Configs: `configs/ceiling/scratch_newsim.yaml` → `configs/ceiling/generated/scratch_newsim/`
- Recipe: `realplant_screen2/term03_nopretanh` with no warm start. That is TD3 via `scripts.rma.train_base_policy`, `rma_mode: history_privileged` (50-step history actor, true-state critic), `term03` shaping with edge termination, `actor_pre_tanh_penalty: 0`, `action_latency_steps: 2`, on the unchanged new sim `sysid_v2_hist4_realplant.yaml`.
- Training caps: 2000 (as before) and 7000 (+5k). Both ran in parallel, seeds 0–4 each, 5 jobs per GPU on GPUs 0 and 1. The +5k cap was started early so it could finish in one night.
- Training length: `total_timesteps: 15M` was an upper bound only. No schedule depends on it, so a run stopped at M is identical to a run configured for M.
- Convergence: checked at 5M, then every +2M. A run counts as converged when `losses/q_loss`, `losses/actor_loss` and `charts/avg_episodic_return` each change by less than 10 % between the two halves of the last 1M steps, and the run has taken off (return > 50).
- Post-processing: actor SWA over the checkpoints in the last 40 % of training, [0.6 M, M]. The best recipe averaged 1.2–2.0M of a 2M run.
- Eval: `scripts.analysis.new_sim_eval`, 100 episodes, 10k cap, seeds 1000000+. This is the same final test as the fine-tuned policies and was never used for selection. Both the SWA policy and the raw checkpoint at M were evaluated.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-11-03_08-19_new-sim-from-scratch-convergence-cap7000.md).

**Related experiments:** [E055](#e055).

**Related task:** [A008](agent_logbook.md#a008).

<a id="e055"></a>

## E055 — 2026-10-30 21:00:00 -05:00 — Training sustained juggling on the new sim (real-plant proxy + 2-step action latency)

The new real-plant sim reproduced hist4's real return (94.0 vs 97.2); from scratch only 1 of 9 runs juggled, while fine-tuned ceiling policies recovered on all 10 seeds.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-31 02:00 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done for screening, fine-tuning seeds 0–4 and the hist4 sim-vs-real check. The 100-episode final test of the selected policies is not done yet.

**Setup and artifacts (from the writeup header):**

- Follows: [`2026-10-30_17-40_ceiling-sim2real-paddle-plant-gap.md`](../notes/scratch/experiments/2026-10-30_17-40_ceiling-sim2real-paddle-plant-gap.md) (why the ceiling policies fail on the robot; how the new sim was built)
- "New sim": = `configs/new_juggle/sysid_v2_hist4_realplant.yaml` + 2 control steps of action latency (`action_latency_steps: 2` in `scripts/rma/train_base_policy.py`, `--action-latency 2` in `scripts/analysis/proxy_sim_eval.py`). `airhockey/` and `sysid_v2_hist4.yaml` (the "original sim") are unchanged.
- Run dirs: `runs/ceiling/realplant_screen1/`, `runs/ceiling/realplant_screen2/`, `runs/ceiling/realplant_seeds34/`; evals `runs/analysis/proxy_sim_eval/{rp_screen1_early_final,rp1_term03_s1,rp2_screen,rp_cap10k,rp_seeds34_sel,h4_orig,h4_new_lat0,h4_new_lat2}/results.json`
- Configs: `configs/ceiling/realplant_screen2.yaml` (seeds 0–2 of the three recipes that worked) and `configs/ceiling/realplant_seeds34.yaml` (seeds 3–4 of the two fine-tune recipes); generated jobs in `configs/ceiling/generated/{realplant_screen2,realplant_seeds34}/`. Screen 1 (`configs/ceiling/realplant_screen1.yaml`) is not committed; its spec is recorded below.
- Code: `init_from: {seed: checkpoint_dir}` in `scripts/ceiling/sweep.py` variants warm-starts a seed from that checkpoint's `training_state.pth` (actor, critics and targets; with `full_checkpoint_load: weights_only` the optimiser, replay and step counter start fresh).

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-31_02-00_new-sim-retraining-and-finetuning.md).

**Related experiments:** [E054](#e054).

**Related task:** [A007](agent_logbook.md#a007).

<a id="e054"></a>

## E054 — 2026-10-30 12:40:00 -05:00 — Why the ceiling policies fail on the real robot: the sim paddle is ~2× too fast

The ceiling policies failed on the robot because the sim paddle moved about 2× faster than the real one, and a real-plant proxy sim reproduced the real results.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-30 17:40 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done. Retraining / fine-tuning results and the hist4 sim-vs-real check: [`2026-10-31_02-00_new-sim-retraining-and-finetuning.md`](../notes/scratch/experiments/2026-10-31_02-00_new-sim-retraining-and-finetuning.md).

**Setup and artifacts (from the writeup header):**

- Question (user): The ceiling policies (`strike_shaped`, `strike_term03`, `edgefix_privcritic_pretanh`) move the paddle slower than the original hist4 policies in sim, and slower still on the real robot, where they juggle poorly. The hist4 policies perform about the same in sim and real.
- Code: (all new, the simulator `airhockey/` is not modified):

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-30_17-40_ceiling-sim2real-paddle-plant-gap.md).

**Related experiments:** [E055](#e055).

**Related task:** [A007](agent_logbook.md#a007).

<a id="e053"></a>

## E053 — 2026-10-30 07:54:00 -05:00 — Retraining the sustained-juggling recipe on a sim without the top-edge velocity bug (Task 2)

Removing the top-edge paddle velocity bug did not produce strikes (51 % edge contacts remained), showing dribbling is driven by puck restitution above 1.

**Question:** After each Box2D sub-step, the simulator clips the paddle back into its workspace (`airhockey/sims/airhockey_box2d.py`, the `_clip_pid_target_to_workspace(pos)` call after `world.Step`). It keeps the paddle body's velocity, so a paddle pinned at the top edge still hands its outward velocity to the paddle–puck restitution model.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-30 12:54 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Builds on: [`2026-10-29_07-49_juggle-ceiling-final-recipe.md`](../notes/scratch/experiments/2026-10-29_07-49_juggle-ceiling-final-recipe.md) (the "dribble" recipe); companion to [`2026-10-30_04-22_natural-strike-shaping.md`](../notes/scratch/experiments/2026-10-30_04-22_natural-strike-shaping.md) (Task 1)
- Run dirs: `runs/ceiling/task2_edgefix/hist50_privcritic_pretanh_edgefix_s{0..4}/`
- Configs: `configs/ceiling/task2_edgefix.yaml` (expanded: `configs/ceiling/generated/task2_edgefix/`)
- Policies: `latest_models/ceiling/edgefix_privcritic_pretanh/seed{0..4}/` (`SOURCE` names the checkpoint)
- GIFs: `eval_gifs/edgefix_privcritic_pretanh/seed{0..4}_fixsim_ep900000_600steps.gif` (fixed sim)
- The fix: `scripts/rma/edge_velocity_fix.py`. Whenever the post-step clip moves the paddle, it removes the outward component of the paddle body's velocity.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-30_12-54_edge-velocity-fix-retrain.md).

**Related experiments:** [E049](#e049), [E050](#e050).

**Related task:** [A006](agent_logbook.md#a006).

<a id="e052"></a>

## E052 — 2026-10-30 07:47:00 -05:00 — Strike shaping with edge-contact termination, 5 seeds (Task 1 follow-up)

Strike shaping with edge-contact termination kept hist4-like strikes and raised survival to 10,000 steps to 79.6 ± 4.8 % over 5 seeds.

**Question:** In round 3, the single seed of `term03_weak3_pout2` was the steadiest strike variant across checkpoints. Does it hold up over 5 seeds, and does it beat `edgehit3_weak3_pout2`?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-30 12:47 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Follows: [`2026-10-30_04-22_natural-strike-shaping.md`](../notes/scratch/experiments/2026-10-30_04-22_natural-strike-shaping.md) (recipe `edgehit3_weak3_pout2`, 73.0 ± 4.9 % at 10k)
- Run dirs: `runs/ceiling/shape_screen3/term03_weak3_pout2_s0/` and `runs/ceiling/shape_seeds_term03/term03_weak3_pout2_s{1..4}/`
- Configs: `configs/ceiling/shape_screen3.yaml` (seed 0), `configs/ceiling/shape_seeds_term03.yaml` (seeds 1–4)
- Policies: `latest_models/ceiling/strike_term03/seed{0..4}/`
- GIFs: `eval_gifs/strike_term03/seed{0..4}_ep900000_600steps.gif`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-30_12-47_strike-shaping-edge-termination-5seeds.md).

**Related experiments:** [E050](#e050).

**Related task:** [A006](agent_logbook.md#a006).

<a id="e051"></a>

## E051 — 2026-10-30 07:34:00 -05:00 — Slower strikes for more sustainable juggling (abandoned)

Penalising puck exit speed raised survival but turned strikes into blocking, and the user abandoned the direction after real-robot tests.

**Question:** The strike recipes send the puck out at ~4.2 m/s. Does a lower puck-exit speed, with strikes kept, make juggling more sustainable (goal ~99 % reach 10k)?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-30 12:34 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: abandoned by the user after real-robot tests ("I don't think slowing down is a good direction"). No 5-seed confirmation, no saved policies.

**Setup and artifacts (from the writeup header):**

- Follows: [`2026-10-30_12-47_strike-shaping-edge-termination-5seeds.md`](../notes/scratch/experiments/2026-10-30_12-47_strike-shaping-edge-termination-5seeds.md) (`strike_term03`, 79.6 ± 4.8 % reach 10k, puck out 4.15 m/s)
- Run dirs: `runs/ceiling/slow_screen1/` (finished), `runs/ceiling/slow_screen2/` (stopped at ~1.9M of 3M steps, not evaluated)
- Configs: `configs/ceiling/slow_screen1.yaml`, `configs/ceiling/slow_screen2.yaml`
- Code: `fast` term in `scripts/rma/motion_shaping.py` (`shape_fast_coef/min/ref`, default off): on contact steps, −fast_coef · clip((|v_puck| − fast_min) / fast_ref, 0, 1)
- Selection: `selection_long`, 32 episodes, 10k cap, checkpoints 1.5M–2.9M plus the final model.
- Hit metrics: `hit_motion`, 10 episodes, 2k cap, on the best checkpoints.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-30_12-34_slower-strike-shaping-abandoned.md).

**Related experiments:** [E052](#e052).

**Related task:** [A007](agent_logbook.md#a007).

<a id="e050"></a>

## E050 — 2026-10-29 23:22:00 -05:00 — Sustained juggling with hist4-like strikes instead of top-edge dribbling (Task 1)

Training-only strike shaping produced hist4-like strikes on 5/5 seeds with 73.0 ± 4.9 % survival to 10,000 steps, versus 99 % for the dribbling recipe.

**Question:** The final ceiling recipe survives 10,000 steps in 99 % of episodes, but it does so by parking the paddle at the top edge of its workspace. There it blocks or dribbles the puck: 92 % of contacts are within 2 cm of the edge, at ~0 m/s forward paddle speed. This relies on the sim's paddle–puck restitution of 1.26 > 1 (and on the edge-clip velocity bug).

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-30 04:22 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (5-seed final test of the chosen recipe). A second 5-seed recipe (`term03_weak3_pout2`) is still training and will be written up in a separate file.

**Setup and artifacts (from the writeup header):**

- Builds on: [`2026-10-29_07-49_juggle-ceiling-final-recipe.md`](../notes/scratch/experiments/2026-10-29_07-49_juggle-ceiling-final-recipe.md) (the "dribble" recipe, `latest_models/ceiling/final_privcritic_pretanh/`)
- Run dirs: `runs/ceiling/shape_screen1/`, `shape_screen2/`, `shape_screen3/`, `shape_screen4/`, `shape_seeds_term03/` (in flight); hit metrics `runs/ceiling/hit_motion/<label>/`; survival evals `runs/ceiling/evals/{selection_long,final}/`
- Configs: `configs/ceiling/shape_screen{1,2,3,4}.yaml`, `configs/ceiling/shape_seeds_term03.yaml` (expanded in `configs/ceiling/generated/<sweep>/`)
- Policies: `latest_models/ceiling/strike_shaped/seed{0..4}/` (`SOURCE` names the checkpoint each was copied from)
- GIFs: `eval_gifs/strike_shaped/seed{0,2,4}_400steps.gif`, plus the dribble policy for comparison: `baseline_final_privcritic_seed0_400steps.gif` (unmodified target sim, seed 900000)
- Recipe: unchanged from the final ceiling recipe (`configs/ceiling/final_privcritic_pretanh.yaml`): 50-step history actor, true-state critic, `actor_pre_tanh_penalty` 0.001, gamma 0.995, 3M steps, 2000-step training cap, ±25 % DR on paddle_density / puck_damping / gravity.
- Added: training-only shaping, `scripts/rma/motion_shaping.py`, wired into `scripts/rma/train_base_policy.py` as `shape_*` args. All terms default to off, so existing recipes are bit-identical. The variables:

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-30_04-22_natural-strike-shaping.md).

**Related experiments:** [E049](#e049).

**Related task:** [A006](agent_logbook.md#a006).

<a id="e049"></a>

## E049 — 2026-10-29 02:49:00 -05:00 — Juggling ceiling on the target sim, final recipe: memory + true-state critic + pre-tanh penalty survives 10,000 steps in 99 % of episodes

The final ceiling recipe (50-step memory, true-state critic, pre-tanh penalty) survived 10,000 steps in 99.0 ± 0.4 % of episodes across 5 seeds on the target sim.

**Question:** How reliably can the best recipe from the first round reach indefinite juggling on the target sim (`configs/new_juggle/sysid_v2_hist4.yaml`, unchanged)? That recipe was 50-step memory + a critic that sees the true state, and 1 of its 3 seeds had collapsed. Do longer training, a longer window or other settings help?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-29 07:49 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Follows: `2026-10-29_00-09_juggle-ceiling-target-sim.md` (named by the writeup but never committed), whose in-flight runs are reported here.
- Configs: `configs/ceiling/final_privcritic_pretanh.yaml`, `hist50_privcritic_4m.yaml`, `hist50_4m.yaml`, `hist100_privcritic.yaml`, `hist50_privcritic_g099_noper.yaml`, `hist50_privcritic_confirm2.yaml`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-29_07-49_juggle-ceiling-final-recipe.md).

**Related task:** [A005](agent_logbook.md#a005).

<a id="e048"></a>

## E048 — 2026-10-21 20:45:00 -05:00 — Original-sensing juggling

Fine-tuning for sustained juggling under the original sensing regressed every trial (best 342.8 mean steps) below the unchanged original actor (660.1).

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-22 01:45 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done; bounded simulation experiments, not indefinite survival.

**Setup and artifacts (from the writeup header):**

- Selected trial: source_g099; selection uses these validation starts.
- Each trial: one training seed, 1M steps; three-parameter physics DR.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-22_01-45_original-sensing-juggle.md).

**Related task:** [A004](agent_logbook.md#a004).

<a id="e047"></a>

## E047 — 2026-10-21 16:41:00 -05:00 — Clean juggling iteration 2 results

Clean-sensor juggling iteration 2 selected the longer-discount policy, which completed the 5,000-step cap on all 16 validation starts.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-21 21:41 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (bounded iteration; not a claim of indefinite survival)

**Setup and artifacts (from the writeup header):**

- Run dirs: `/scratch/cluster/mrudolph/documents/air-hockey-rl/runs/td3/juggle_iterations`
- Selected trial: `long_discount`; validation score `(1.0, 5000.0, 5000.0)`

![Clean-sensor juggling rollout of the selected longer-discount policy](assets/juggling/iteration-2-long_discount.gif)

Compact copy of one validation episode of the selected policy; a single episode, not aggregate reliability.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-21_21-41_clean-juggle-iteration-2.md).

**Related task:** [A003](agent_logbook.md#a003).

<a id="e046"></a>

## E046 — 2026-10-21 16:14:00 -05:00 — Clean juggling iteration 1 results

Clean-sensor juggling iteration 1 selected the original upper-half reward (2/16 genuine 5,000-step completions); the memory variant failed.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-21 21:14 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (bounded iteration; not a claim of indefinite survival)

**Setup and artifacts (from the writeup header):**

- Run dirs: `/scratch/cluster/mrudolph/documents/air-hockey-rl/runs/td3/juggle_iterations`
- Selected trial: `upper`; validation score `(0.125, 1005.625, 1011.9375)`

![Clean-sensor juggling rollout of the selected iteration-1 policy](assets/juggling/iteration-1-upper.gif)

Compact copy of one validation episode of the selected original-reward policy; a single episode, not aggregate reliability.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-21_21-14_clean-juggle-iteration-1.md).

**Related task:** [A003](agent_logbook.md#a003).

<a id="e045"></a>

## E045 — 2026-10-21 14:00:00 -05:00 — Bounded residual CQL comparison for sustained juggling

Bounded residual CQL preserved juggling better at the first 100k-step snapshot, with mixed scenario gains and no 2k-step cap completions (in flight when recorded).

**Question:** Can bounded residual adaptation avoid the early survival degradation observed when updating the whole pretrained actor under the corrected observation timing?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-21 19:00 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight (first 100k validation snapshot)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sustained_20261021_residual/{res_g0975,res_g099,res_g0995}/seed0/`
- Configs: `configs/td3/sustained/res_g*.yaml`, `configs/new_juggle/sustained/juggle.yaml`
- Follows: [full-policy warm-start campaign](../notes/scratch/experiments/2026-10-21_18-50_sustained-juggle-warm-start.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-21_19-00_sustained-juggle-residual-cql.md).

**Related experiments:** [E044](#e044).

**Related task:** [A003](agent_logbook.md#a003).

<a id="e044"></a>

## E044 — 2026-10-21 13:50:00 -05:00 — Full-policy warm-start campaign for sustained juggling

A warm-started sustained-juggling campaign was launched over three discounts; at about 300k steps seed-0 validation stayed below the source policy (in flight when recorded).

**Question:** Does simulation-only training from an existing juggling actor, with corrected failure handling and critic warmup, improve long-horizon reliability without increasing control gains?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-21 18:50 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight (snapshot at approximately 300k steps of seed 0)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sustained_20261021_warm/{g0975,g099,g0995}/`
- Configs: `configs/new_juggle/sustained/juggle.yaml`, `configs/td3/sustained/{g0975,g099,g0995}.yaml`; run-local copies and `source_snapshot/` record provenance
- Follows: [scratch pilot](../notes/scratch/experiments/2026-10-21_18-44_sustained-juggle-scratch-pilot.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-21_18-50_sustained-juggle-warm-start.md).

**Related experiments:** [E043](#e043), [E045](#e045).

**Related task:** [A003](agent_logbook.md#a003).

<a id="e043"></a>

## E043 — 2026-10-21 13:44:00 -05:00 — Scratch pilot for sustained juggling exposed failure-label and initialization issues

A from-scratch sustained-juggling pilot showed no useful juggling at 100k steps and was stopped after exposing failure-truncation semantics.

**Question:** Can longer-horizon, fixed-step TD3 learn sustained juggling while preserving identified control gains and introducing more realistic observation timing?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-21 18:44 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: abandoned (checkpoints retained)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sustained_20261021/{g0975,g099,g0995}/seed0/`
- Configs: immutable run-local `args.yaml` / `config.yaml`; current `configs/td3/sustained/` files describe the subsequent warm-start campaign, not this pilot

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-21_18-44_sustained-juggle-scratch-pilot.md).

**Related experiments:** [E044](#e044).

**Related task:** [A003](agent_logbook.md#a003).

<a id="e042"></a>

## E042 — 2026-10-18 04:29:00 -05:00 — Sim2sim: hist4 juggle policies under a newest-frame camera (queue removed)

A newest-frame camera helps only if camera latency is below about 50 ms, and even zero latency cost 12.6 return, so retraining with the measured lag remained necessary.

**Question:** Suppose the robot reads the newest camera frame each step (grab thread or `CAP_PROP_BUFFERSIZE=1`) instead of the oldest frame in the V4L2 queue. Does the policy recover the source-sim return?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 09:29 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: policies `runs/td3/sysid_v2_real_workspace/hist4_seed{0..4}/juggle_sysid_v2_hist4/checkpoint_1975000`; output `runs/td3/sysid_v2_real_workspace/newest_frame_sim2sim/{grab0,grab25,grab50,grab75,grab100,lagcam}/` (`summary.md`, `results.json`)
- Eval script: `scripts/td3/extras/eval_occlusion_map_sim2sim.py --episodes 40` (seeds 1000–1039, paired across envs and policies)
- Follows: [`2026-10-18_08-03_puck-camera-lag-sim2sim.md`](../notes/scratch/experiments/2026-10-18_08-03_puck-camera-lag-sim2sim.md), [`2026-10-18_07-51_real-camera-frame-staleness.md`](../notes/scratch/experiments/2026-10-18_07-51_real-camera-frame-staleness.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_09-29_newest-frame-camera-sim2sim.md).

**Related experiments:** [E037](#e037), [E039](#e039).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e041"></a>

## E041 — 2026-10-18 03:27:00 -05:00 — Data-recycling online fine-tune (4 trials × 20 episodes) on the puck-lag sim

Data-recycling online fine-tuning (4 trials × 20 episodes) halved the fine-tuning loss but never beat the unchanged policy on the puck-lag sim.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 08:27 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Root: `runs/td3/sysid_v2_real_workspace/puck_lagcam_online_finetune/online_recycle_alpha0.5/`
- Target: `configs/new_juggle/sysid_v2_hist4_puck_lagcam.yaml` (120 ms puck-only lag on a 30 fps grid). Same root, manifest and source policies as [`2026-10-18_08-13_puck-lag-online-finetune-10eps.md`](../notes/scratch/experiments/2026-10-18_08-13_puck-lag-online-finetune-10eps.md).
- Per seed: 4 trials of 20 online episodes each.
- Each trial restarts from the source checkpoint: actor, critics, targets and Adam state.
- Trial t ≥ 1 samples every batch as (1 − α)·Unif(D0) + α·Unif(D_online).: D0 is the saved online buffers of trials < t.
- α rises linearly from 0.5 to 1 over the 20 rounds: (`--recycle-anneal-episodes 20` instead of the default 100, to match the trial length).
- Recipe otherwise unchanged: the real-robot args file, no warm start.
- Evaluation: a deterministic 10-episode eval after every round, on fixed seeds identical across trials, rounds and seeds.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_08-27_puck-lag-recycle-4x20.md).

**Related experiments:** [E040](#e040).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e040"></a>

## E040 — 2026-10-18 03:13:00 -05:00 — 10-episode online fine-tuning of the hist4 juggle policies on the puck-lag sim

Ten episodes of online fine-tuning on the puck-lag sim lowered return from 54.9 to 38.7 on every seed instead of recovering it.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 08:13 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Root: `runs/td3/sysid_v2_real_workspace/puck_lagcam_online_finetune/`
- Target: `configs/new_juggle/sysid_v2_hist4_puck_lagcam.yaml`. This is the 120 ms puck-only lag on a 30 fps frame grid (120–153 ms) from [`2026-10-18_08-03_puck-camera-lag-sim2sim.md`](../notes/scratch/experiments/2026-10-18_08-03_puck-camera-lag-sim2sim.md).
- Source policies: `runs/td3/sysid_v2_real_workspace/hist4_seed{0..4}/juggle_sysid_v2_hist4/checkpoint_1975000/training_state.pth`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_08-13_puck-lag-online-finetune-10eps.md).

**Related experiments:** [E039](#e039).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e039"></a>

## E039 — 2026-10-18 03:03:00 -05:00 — Sim2sim: the real camera's 120–150 ms puck lag, put into the sim

Putting the measured 120–135 ms puck camera lag into the sim more than halved hist4 juggle return (108.7 → about 46), the largest single factor found.

**Question:** On the robot, the camera puck trails the robot telemetry by about 120–150 ms. The paddle observation is fresh telemetry. The sim delays puck and paddle together by 25 ms, so there is no relative lag. How much do the hist4 juggle policies lose when the sim puck observation lags by the real amount?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 08:03 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: policies `runs/td3/sysid_v2_real_workspace/hist4_seed{0..4}/juggle_sysid_v2_hist4/checkpoint_1975000`; output `runs/td3/sysid_v2_real_workspace/puck_lag135_sim2sim/` and `.../puck_lagcam_sim2sim/` (`summary.md`, `results.json`)
- Eval script: `scripts/td3/extras/eval_occlusion_map_sim2sim.py` (a generic paired source/target eval despite its name)
- Follows: [`2026-10-18_07-51_real-camera-frame-staleness.md`](../notes/scratch/experiments/2026-10-18_07-51_real-camera-frame-staleness.md) and [`2026-10-15_19-43_real-rollout-sim2real-gap-sources.md`](../notes/scratch/experiments/2026-10-15_19-43_real-rollout-sim2real-gap-sources.md) §1

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_08-03_puck-camera-lag-sim2sim.md).

**Related experiments:** [E033](#e033), [E037](#e037).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e038"></a>

## E038 — 2026-10-18 03:01:00 -05:00 — State distribution of the real hist4 juggle rollouts vs the offset-sim replay buffers, and whether high-return real episodes are more sim-like

Real hist4 juggle states were covered by the sim replay buffers but separable (classifier AUC 0.94), and high-return real episodes were not more sim-like.

**Question:** How do the states seen by the policy on the real robot compare with the states in the sim replay buffer? And are the high-return real episodes closer to the sim distribution than the low-return ones?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 08:01 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (analysis only)

**Setup and artifacts (from the writeup header):**

- Run dirs: real `results/eval_4_tasks_of_policies_hist4_2026-09-19/juggle_sysid/data_20261014-201743` (10 eps, 1,020 steps); sim buffers `runs/td3/sanity_hist4_retrain/sanity_hist4_seed{0-4}/training_state.pth` (`success_replay_buffer`, 1M each = last 1M of 3M steps)
- Configs: `configs/new_juggle/sysid_v2_hist4.yaml` (with the real x/y offsets + paddle workspace, commit af73fbe)
- Outputs: `results/eval_4_tasks_of_policies_hist4_2026-09-19/state_dist_sim_vs_real/` (`compare_states.py`, `fig1`–`fig6`, `summary.json`, `report.html`)
- Confound: the eval policy (`data/policies_hist4_2026-09-19/juggle/sysid`, pre-offset) is not on this machine. The buffer comes from a different hist4 policy with exploration noise 0.1.
- Coverage: 2.8 % of real states beyond the sim held-out p99 NN distance (1 % expected); 6.7 % beyond p95. Out-of-distribution states are driven mainly by puck vx (39 %) and puck x (30 %).
- Classifier AUC: full obs + last action 0.94; last action 0.88 (mostly policy differences + the 8-step hold); paddle history 0.82; puck history 0.79; current xy 0.76; occlusion flags 0.54.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_08-01_real-vs-sim-buffer-state-distribution.md).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e037"></a>

## E037 — 2026-10-18 02:51:00 -05:00 — Real camera frames: stale, in order, and unevenly spaced

Real camera frames were in order but late (median 151 ms image lag) and alternately 33 / 66 ms apart, so per-step puck speed zigzags by ±50 %.

**Question:** The camera read may be returning buffered, old frames. If so, does that show up in the saved data, and would it look like the puck jumping back and then snapping forward?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 07:51 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (analysis of existing data; the on-robot fix test is still open)

**Setup and artifacts (from the writeup header):**

- Data: the four canonical 2026-10-14 hist4 real eval runs in `results/eval_4_tasks_of_policies_hist4_2026-09-19/`
- Scripts and figure: `results/eval_4_tasks_of_policies_hist4_2026-09-19/camera_staleness/` (`stale1.py`, `stale2.py`, `stale_fig.py`, `juggle_trajectory_data0_camera_lag.png`)
- Follows: [`2026-10-15_19-43_real-rollout-sim2real-gap-sources.md`](../notes/scratch/experiments/2026-10-15_19-43_real-rollout-sim2real-gap-sources.md), §1 (camera latency ≈ 120 ms)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_07-51_real-camera-frame-staleness.md).

**Related experiments:** [E033](#e033).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e036"></a>

## E036 — 2026-10-18 02:44:00 -05:00 — Real start states + the real 8-step zero-action hold, in sim

Adding the real 8-step zero-action hold at episode start changed nothing beyond noise, ruling out start conditions as the cause of the real drop.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 07:44 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Follows: [`2026-10-18_07-38_real-start-states-sim2sim.md`](../notes/scratch/experiments/2026-10-18_07-38_real-start-states-sim2sim.md). Same policies, starts, seeds and config; only the hold is added.
- Output: `runs/td3/sysid_v2_real_workspace/real_start_sim2sim_hold8/`
- Command: `scripts/td3/extras/eval_real_start_sim2sim.py --hold-steps 8` (other arguments as in the previous note)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_07-44_real-start-states-with-8-step-hold.md).

**Related experiments:** [E035](#e035).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e035"></a>

## E035 — 2026-10-18 02:38:00 -05:00 — Sim eval from the real-robot episode start states

Starting sim episodes from the 40 real start states slightly raised return (110.6 → 120.8–124.0), so start states do not explain the real drop.

**Question:** The sim's juggle reset is broad. The puck spawns uniformly over the far ⅔ of the table at 0–0.5 m/s in a random direction, and the paddle spawns uniformly in the workspace. The real robot starts every episode from the end of the scripted reset strike, which is much narrower:

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-18 07:38 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: policies `runs/td3/sysid_v2_real_workspace/hist4_seed{0..4}/juggle_sysid_v2_hist4/checkpoint_1975000`; output `runs/td3/sysid_v2_real_workspace/real_start_sim2sim/` (`summary.md`, `results.json`, `real_starts.json`)
- Config: `configs/new_juggle/sysid_v2_hist4.yaml` (unchanged; the start states are injected at reset)
- Script: `scripts/td3/extras/eval_real_start_sim2sim.py`
- Related: [`2026-10-15_19-43_real-rollout-sim2real-gap-sources.md`](../notes/scratch/experiments/2026-10-15_19-43_real-rollout-sim2real-gap-sources.md), [`2026-10-16_02-05_occlusion-map-sim2sim.md`](../notes/scratch/experiments/2026-10-16_02-05_occlusion-map-sim2sim.md)
- Start states.: There is one start state per real episode: 40 unique episodes from the four canonical 2026-10-14 runs (juggle, puck_goal, puck_goal_vel, puck_vel). All four tasks use the same reset policy.

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-18_07-38_real-start-states-sim2sim.md).

**Related experiments:** [E033](#e033), [E034](#e034).

**Related task:** [A002](agent_logbook.md#a002).

<a id="e034"></a>

## E034 — 2026-10-15 21:05:00 -05:00 — Sim2sim: does the real-robot puck-occlusion map hurt the hist4 juggle policies?

Adding the real position-dependent occlusion map in sim lowered hist4 juggle return from 108.7 to 90.0, which is real but far short of the observed sim-to-real drop.

**Question:** The real puck detector drops the puck mostly in one strip of the table: the logo and the band below it, x ≈ −0.3…+0.1. The sim models occlusion as a uniform 5 %. If we add the measured position-dependent occlusion to the sim, how much do the hist4 sysid-v2 juggle policies lose?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-16 02:05 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: policies `runs/td3/sysid_v2_real_workspace/hist4_seed{0..4}/juggle_sysid_v2_hist4/checkpoint_1975000`; eval output `runs/td3/sysid_v2_real_workspace/occlusion_map_sim2sim/` (`summary.md`, `results.json`)
- Configs: source `configs/new_juggle/sysid_v2_hist4.yaml`; target `configs/new_juggle/sysid_v2_hist4_occlusion_map.yaml` (= source + `occlusion_map_path`); map `configs/new_juggle/occlusion_maps/real_20261014_no_ends.json`
- Related: [`2026-10-15_19-43_real-rollout-sim2real-gap-sources.md`](../notes/scratch/experiments/2026-10-15_19-43_real-rollout-sim2real-gap-sources.md) (where the position-dependent detector dropouts were found)
- The map.: P(occluded | true puck in a 10 cm cell) comes from the real hist4 evals of 2026-10-14:
- The sim model.: A new option in `airhockey/sims/airhockey_box2d.py`, `occlusion_map_path` (default `None`; with it unset no new code runs):

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-16_02-05_occlusion-map-sim2sim.md).

**Related experiments:** [E033](#e033).

**Related task:** [A001](agent_logbook.md#a001).

<a id="e033"></a>

## E033 — 2026-10-15 14:43:00 -05:00 — Sources of sim-vs-real mismatch in the 2026-10-14 hist4 zero-shot real rollouts

The 2026-10-14 real rollouts revealed about 120 ms camera latency, a real paddle 2–3× slower than the sim, and frequent detector-miss occlusions as sim-vs-real gap sources.

**Question:** The hist4 sysid-v2 policies drop sharply sim → real: juggle 130 → 48, puck_goal 8/10 → 1/10, puck_goal_vel 6/10 → 0/10, puck_vel 23.7 → 1.4. Which things happen on the real system that the simulator does not model? We had a starting suspicion that the camera-tracked puck stutters: it freezes, jumps on re-acquire, and so on.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-10-15 19:43 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (analysis only, no fixes applied)

**Setup and artifacts (from the writeup header):**

- Run dirs: `results/eval_4_tasks_of_policies_hist4_2026-09-19/` — `juggle_sysid/data_20261014-201743`, `puck_goal_sysid/data_20261014-210939`, `puck_goal_vel_sysid/data_20261014-211942`, `puck_vel_sysid/data_20261014-220834` (sim-vs-real table: `results_table.md` there)
- Configs: real `configs/real_configs/rollout_td3_config_hist4.yaml`; sim reference `configs/new_juggle/tasks_v2/sim_sysid_juggle.yaml` with `hist_len: 4`
- Data: all 47 `episode_hdf5/*/*.hdf5` files in the four run folders (juggle 10, puck_goal 11, puck_goal_vel 11, puck_vel 15), 3,437 policy steps. Each step has:
- Independent puck detector: an HSV red-blob detector run on every saved frame. A pixel→obs-frame homography was fitted with RANSAC on the logged visible detections (2,933 / 2,975 inliers). On frames where both detectors see the puck they agree to a median 2.2 mm (p90 5.1 mm).
- Camera latency: a dark-blob paddle tracker in the image was compared with the robot telemetry `pose` at different time lags.
- Paddle replay: each episode's real `policy_action` sequence was run through the Box2D paddle (sysid v2 gains, hist_len 4, puck disabled), starting from the real start pose. A one-step test also drove the sim PID with the robot's own post-filter target from the real state at every step.
- Sim reference: (`airhockey/sims/airhockey_box2d.py`):

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-10-15_19-43_real-rollout-sim2real-gap-sources.md).

**Related experiments:** [E022](#e022), [E024](#e024), [E031](#e031).

**Related task:** [A001](agent_logbook.md#a001).

<a id="e032"></a>

## E032 — 2026-09-18 20:50:00 -05:00 — Sysid v2: the four fits compiled into one canonical sim config, and the four puck tasks retrained on it under sysid / wrong-sysid / DR (5-frame, long-history) / RMA with two randomization sets

On the compiled sysid v2 sim, 25 %-low sysid lost 40–50 % everywhere, long-history DR was best on the dense tasks, and sysid ≈ 5-frame DR were best on the goal tasks (single seeds).

**Question:** With every identified parameter in one config, how do the policies of the four puck tasks (juggle, puck_vel, puck_goal, puck_goal_vel; touch / reach / reach_vel were dropped) compare when trained on (a) the identified sim, (b) a sim whose identified parameters are all 25 % lower, (c) ±25 % domain randomization with the 5-frame history obs, (d) the same DR with a 50-step history, and (e) RMA — each DR case with the three canonical randomized parameters and with the full identified set? Sim evaluation now; real-robot evaluation of the same policies later.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-19 01:50 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (all 40 jobs rc 0, final paired evaluation 2026-09-19 ~11:00 UTC) — **revised 2026-09-19 ~03:30 UTC**: touch / reach / reach_vel dropped (user), the goal tasks added under long-history / RMA (HER path added to `scripts/rma/train_base_policy.py`) → 32 training cells + 8 RMA phase-2 jobs on 4 GPUs (2 per GPU); the eight juggle cells launched at 01:50 were kept (two finished, six adopted by the relaunched runner); `runs/td3/sysid_v2_20260919/status.md` is the live status, `summary.md` + `final_eval/summary.md` appear when everything is done

**Setup and artifacts (from the writeup header):**

- Run dir: `runs/td3/sysid_v2_20260919/` (gitignored; `<cell>/`, `<cell>.stdout.log`, `campaign.log`)
- Configs: `configs/new_juggle/sysid_v2_hist2.yaml` (the compiled parameters), generated `configs/new_juggle/tasks_v2/sim_{sysid,low25,dr3,drfull}_<task>.yaml`, `configs/td3/tasks_v2/<task>_<method>.yaml` (+ `manifest.json`, `README.md`), `configs/rma/tasks_v2/<task>_rma_*_phase2.yaml`
- Code: `scripts/td3/extras/make_sysid_v2_configs.py` (generator), `run_sysid_v2_campaign.py` (scheduler: N jobs per GPU, RMA phase 2 chained, resume with adoption of live trainers, status / summary), `eval_sysid_v2_campaign.py` (paired final evaluation); HER in the RMA / long-history trainer: `scripts/rma/train_base_policy.py` (+ `env_wrapper.py` goal mode, `evaluate.FlatGoalEnv`, `networks.step_feature_dim` accepting the goal suffix), doc [`rma-baseline.md`](../notes/scratch/experiments/../../docs/training/rma-baseline.md#goal-conditioned-tasks-her-2026-09-19)
- Sysid inputs: [`2026-09-10_01-30`](../notes/scratch/experiments/2026-09-10_01-30_sysid-train-val-pipeline.md) (puck, walls), [`2026-09-19_01-35`](../notes/scratch/experiments/2026-09-19_01-35_paddle-pid-pooled-refit-reversal-jerk.md) (paddle PID), [`2026-09-11_01-21`](../notes/scratch/experiments/2026-09-11_01-21_paddle-puck-collision-cmaes-sysid.md) + [`2026-09-18_23-30`](../notes/scratch/experiments/2026-09-18_23-30_offset-paddle-puck-collisions-replay.md) (paddle–puck)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-19_01-50_sysid-v2-compiled-params-policy-campaign.md).

**Related experiments:** [E016](#e016), [E019](#e019), [E027](#e027), [E030](#e030), [E031](#e031).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e031"></a>

## E031 — 2026-09-18 20:35:00 -05:00 — Paddle PID gains refit on the pooled lines / arcs + reversal-jerk sessions — the lines-only optimum overshoots reversals, the pooled optimum is promoted

A pooled PID refit on lines, arcs and reversal-jerk sessions (kp 7532 / ki 1929 / kd 0) cut held-out error from 23.2 to 17.5 mm and was promoted into sysid v2.

**Question:** Do the CMA-ES paddle gains fitted on straight lines and arcs (kp 5496 / ki 5883 / kd 0, 15.2 mm) hold up on a session of hard reversals, and what single gain set fits both sessions?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-19 01:35 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (gains promoted into `configs/new_juggle/sysid_v2_hist2.yaml`)

**Setup and artifacts (from the writeup header):**

- Supersedes: (as the reference gains): [`2026-09-10_03-39_paddle-pid-cmaes-sysid.md`](../notes/scratch/experiments/2026-09-10_03-39_paddle-pid-cmaes-sysid.md) — that fit stays valid for its own session
- Run dirs: (gitignored): `sysid/paddle_pid/results/cmaes_20260919_paddle_motion_and_jerk/` (main, + `overlays/` of the 45 val trials), `…/cmaes_20260910_reversal_jerk_only/`, `…/eval_20260919_reference_gains_pooled/`, `…/eval_20260919_reference_gains_paddle_motion/`, `…/eval_reversal_jerk_reference_gains/`
- Data: `/data2/air_hockey/vertical_horizontal_diagonal_arc_paddle_motion_20260909_2024` (81 trials, lines + arcs) + **new** `/data2/air_hockey/reversal_jerk_20260910_1921` (63 trials, 2026-09-10 19:43–20:33 CDT; `jerk_<idx>_<cond>_delta<d>_out<n>_slow<m>.hdf5`: out, reverse, slow down; `up_down` x-moves of 10 steps that saturate at the workspace limit, `right_left` y-moves of 20–22 steps; hist_len 1, same lims)
- Code: `sysid/paddle_pid/code/dataset.py` (jerk layout, several sessions pooled, aborted trials from file attrs — the session manifest only lists the last restart), `fit_pid_cmaes.py` / `evaluate_gains.py` / `render_overlays.py` take `--input-dir A B …`; per-session errors in the summary; `report.plot_step_errors` handles unequal trial lengths
- Doc: [`sysid/paddle-pid.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/paddle-pid.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-19_01-35_paddle-pid-pooled-refit-reversal-jerk.md).

**Related experiments:** [E022](#e022).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e030"></a>

## E030 — 2026-09-18 18:30:00 -05:00 — Offset (oblique) paddle–puck collisions replayed with the head-on sysid parameters — exit speed and angle errors, no fitting

Replaying oblique paddle–puck hits with the head-on parameters matched exit speed to 7.5 % up to 5 cm offset, but exit angles were 1.9× too large.

**Question:** Take the paddle–puck parameters identified on head-on collisions and replay the *offset* session (same release and paddle action, paddle commanded 3–11 cm beside the puck lane) in the sim, assuming the puck comes straight down the table into the measured contact position. How wrong are the simulated exit speed and exit angle?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-18 23:30 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (evaluation + videos; nothing fitted, nothing promoted)

**Setup and artifacts (from the writeup header):**

- Run dir: `sysid/paddle_puck_collision/results/offset_robot_data_collection_puck_collision_change_angle_20260910_1818/` (gitignored): `summary.md`, `per_trial.csv`, `all_trials.csv`, `evaluations.json`, `plots/exit_vs_offset.png`, `plots/trial_fits.png`, `videos/{gifs,mp4,png}/` + `videos/mosaic_y*.png`
- Data: `/data2/air_hockey/robot_data_collection_puck_collision_change_angle_20260910_1818/` (30 trials, recorded 2026-09-10 18:18–18:37 CDT, right after the head-on session; linked at `sysid/paddle_puck_collision/data/`)
- Parameters: the head-on fit `sysid/paddle_puck_collision/results/cmaes_20260910_puck_collision/` — e = 0.631, m_paddle/m_puck = 397.5 (gain 1.627), camera lag 102 ms, speed-estimation settings ([`2026-09-11_01-21`](../notes/scratch/experiments/2026-09-11_01-21_paddle-puck-collision-cmaes-sysid.md))
- Code: new `sysid/paddle_puck_collision/code/evaluate_offset_collisions.py`; `HeadOnCollider.run(..., dy=)` (lateral lane offset), `SpeedConfig.oblique` (2-D separation / re-contact gates), `CollisionRenderer(offset=True)`
- Doc: [`sysid/paddle-puck-collision.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/paddle-puck-collision.md) ("Offset collisions")
- Session: one condition (release 1/2 ≈ 0.7 m/s at the paddle, action 0.66 ≈ 0.7 m/s paddle),
- Measurement: exactly the head-on tool (change-point split, damped free-flight fits before /

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-18_23-30_offset-paddle-puck-collisions-replay.md).

**Related experiments:** [E027](#e027).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e029"></a>

## E029 — 2026-09-18 17:40:00 -05:00 — Real-vs-Box2D overlays of representative puck free-flight windows and wall bounces under the identified parameters

Real-vs-Box2D overlays under the identified parameters gave about 1 cm free-flight error over 1 s and 3–40 % side-wall exit-speed error, and exposed an integrator drift.

**Question:** Show, for verification and visualisation, five representative real trajectories of each kind (free flight, side-wall bounce) with the Box2D puck under the identified parameters played on top of the real one — and check that what the simulator does matches what the fits assumed.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-18 22:40 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (tooling + reference renders; nothing promoted, no fit changed)

**Setup and artifacts (from the writeup header):**

- Run dirs: `sysid/puck_dynamics/results/mouse_dataset/overlays/` (the integrator-compensated variant is not kept; regenerate with `--integrator-compensation --out …`), `sysid/wall_collision/results/mouse_dataset/overlays/` (gitignored)
- Code: new `sysid/common/table_scene.py`, `sysid/puck_dynamics/code/render_overlays.py`, `sysid/wall_collision/code/render_overlays.py`
- Fits shown: puck g = −0.73, γ = 0.11; `side_wall_restitution` = 0.90 (end 0.55, not identified) — the 2026-09-10 mouse-dataset fits, regenerated in the new `sysid/` layout the same day ([`sysid/README.md`](../notes/scratch/experiments/../../../sysid/README.md))
- Docs: [`sysid/puck-free-flight.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/puck-free-flight.md), [`sysid/puck-wall-collision.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/puck-wall-collision.md) ("Overlays" rows)
- Free flight: env from `sim_config_fitted.yaml` (noise / delays off, paddle parked in the

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-18_22-40_puck-wall-real-vs-sim-overlays.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e028"></a>

## E028 — 2026-09-18 16:00:00 -05:00 — RMA vs fair baselines: long-history TD3 control (same 50-step window, no privileged latent) and two more plain-DR seeds

A long-history TD3 control (192.5 ID) beat RMA adapted (149.5) and plain DR (133), showing RMA's advantage came mostly from its 50-step window.

**Question:** The 2026-09-11 comparison put RMA (deployable policy = 50-step state/action window → adaptation module → z → π) against a plain-DR TD3 policy that sees only the 5-frame observation, and against a single baseline seed. Two confounds: (1) RMA has 10× more history than the baseline; (2) one seed. Is the RMA advantage the supervised privileged latent, or just the longer window (or noise)?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-18 21:00 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Supersedes: (the policy comparison of): [`2026-09-11_01-05_rma-td3-baseline.md`](../notes/scratch/experiments/2026-09-11_01-05_rma-td3-baseline.md) — its latent-fit results stand; its "RMA ≈ 25 above plain DR" conclusion does not
- Run dirs: new `runs/rma/history_juggle_dr_seed{0,1}` (long-history control, `rma_mode: history`), `runs/rma/td3_dr_juggle_seed{1,2}` (plain DR, `td3_training_dr`, same hist2 pm25 sim config as the on-disk seed 0 `runs/td3/tasks_20260904/dr/juggle_dr`); reused `runs/rma/juggle_dr_phase1_seed{0,1}` + `/phase2` (RMA); paired eval `runs/rma/paired_eval/`
- Configs: `configs/rma/history_juggle_dr.yaml` (new), `configs/rma/rma_juggle_dr_phase{1,2}.yaml`, `configs/td3/tasks/juggle_dr.yaml` with `--config configs/new_juggle/zeroshot_ablations/sim_paramrand_pm25.yaml`
- Code: `scripts/rma/` — `HistoryActor` / `HistoryEnvVector` / `rma_mode: history` in `train_base_policy.py`, `eval_paired.py` (new); design in `notes/docs/training/rma-baseline.md` §"The fair control"
- Assets: [`2026-09-18_21-00_rma-fair-baselines-long-history-control-assets/`](../notes/scratch/experiments/2026-09-18_21-00_rma-fair-baselines-long-history-control-assets/) — `paired_eval.md/.json`, `paired_eval_ood.json`, `summary_phase1_all.md`, `rma_results.png`

![RMA versus long-history TD3 and plain DR results](../notes/scratch/experiments/2026-09-18_21-00_rma-fair-baselines-long-history-control-assets/rma_results.png)

Summary figure saved with the writeup: training curves and paired evaluation including the long-history TD3 control.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-18_21-00_rma-fair-baselines-long-history-control.md).

**Related experiments:** [E026](#e026).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e027"></a>

## E027 — 2026-09-10 20:21:00 -05:00 — Paddle–puck restitution and mass ratio fitted jointly with CMA-ES on the scripted head-on collision session

CMA-ES on head-on collisions pinned the paddle–puck gain at 1.627 (sim 1.504), but restitution and mass ratio were exactly degenerate, so nothing was promoted.

**Question:** Identify the paddle–puck restitution `e` and the mass ratio `r = m_paddle/m_puck` of the Box2D contact from real head-on collisions, matching only the puck's incoming and outgoing speeds (paddle speed taken from the robot), after selecting the best three takes per condition.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-11 01:21 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (fit + tooling; nothing promoted to configs)

**Setup and artifacts (from the writeup header):**

- Run dirs: `sysid/paddle_puck/cmaes_20260910_puck_collision/` (gitignored; `summary.md`, CSVs, plots)
- Data: `/data2/air_hockey/robot_data_collection_puck_collision_20260910_1719/` (44 files, 12 conditions)
- Configs: base `configs/new_juggle/sysid_best_params_hist2.yaml`; fitted `…/sim_config_fitted.yaml` (not copied into `configs/`)
- Code: new `scripts/sysid/paddle_puck/` (dataset, speeds, sim_collision, cmaes_fit, report, `fit_collision_cmaes.py`, tests)
- Doc: [`notes/docs/environments/real-world/sysid/paddle-puck-collision.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/paddle-puck-collision.md)
- Related: [`2026-09-10_02-49_paddle-puck-mass-ratio.md`](../notes/scratch/experiments/2026-09-10_02-49_paddle-puck-mass-ratio.md) (predicted the degeneracy), [`2026-09-10_03-39_paddle-pid-cmaes-sysid.md`](../notes/scratch/experiments/2026-09-10_03-39_paddle-pid-cmaes-sysid.md) (same CMA-ES / validation pattern)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-11_01-21_paddle-puck-collision-cmaes-sysid.md).

**Related experiments:** [E020](#e020), [E022](#e022).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e026"></a>

## E026 — 2026-09-10 20:05:00 -05:00 — RMA (Rapid Motor Adaptation) baseline with TD3 on the canonical ±25 % physics DR — latent fit and policy performance

An RMA baseline with TD3 beat plain DR by about 25 return in distribution, but its base policy largely ignored the latent and φ fit only R² 0.43–0.62.

**Question:** Does an explicit-adaptation baseline (RMA: privileged latent z = μ(e) trained with the policy, then a supervised adaptation module φ that infers ẑ from the 50-step state/action history) beat, match or trail the paper's implicit scheme (plain TD3 on the same ±25 % physics randomization, which must infer the dynamics from its 5-frame observation history) on the canonical juggle task, and how well does φ actually recover the latent / the physics parameters?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-11 01:05 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (2 phase-1 seeds × 2M steps, 2 phase-2 runs × 400k on-policy steps, one 40-iteration / 800k phase-2 variant in the addendum)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/rma/juggle_dr_phase1_seed{0,1}` (phase 1), `runs/rma/juggle_dr_phase1_seed{0,1}/phase2` (phase 2), `runs/rma/juggle_dr_phase1_seed0/phase2_long` (40 iterations, 800k-step dataset); baseline `runs/td3/tasks_20260904/dr/juggle_dr` (plain DR TD3, 2026-09-04, hist2, same sim config / recipe / eval seed, single seed)
- Configs: `configs/rma/rma_juggle_dr_phase1.yaml`, `configs/rma/rma_juggle_dr_phase2.yaml`; sim `configs/new_juggle/zeroshot_ablations/sim_paramrand_pm25.yaml`
- Code: `scripts/rma/` — design + the TD3-instead-of-PPO assessment in `notes/docs/training/rma-baseline.md`
- Assets: [`2026-09-11_01-05_rma-td3-baseline-assets/`](../notes/scratch/experiments/2026-09-11_01-05_rma-td3-baseline-assets/) — `rma_results.png` (figure), `summary.md` (full tables from `scripts/rma/summarize.py`), `latent_usage_seed{0,1}.csv`

![RMA TD3 baseline training and evaluation results](../notes/scratch/experiments/2026-09-11_01-05_rma-td3-baseline-assets/rma_results.png)

Summary figure saved with the writeup: phase-1 training curves and paired ID / OOD evaluation of the RMA variants against plain DR.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-11_01-05_rma-td3-baseline.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e025"></a>

## E025 — 2026-09-10 01:30:00 -05:00 — TD3 + hindsight experience replay on the sparse puck-goal position / velocity tasks

HER solved the sparse puck-goal position task (79 % final success vs 3 % without HER) and reached 40 % on position+speed, while the velocity-vector goal stayed ≤ 5 %.

**Question:** Can the canonical TD3 recipe learn the goal-conditioned puck tasks (send the puck to a goal position in the upper half; the same with a goal velocity) from the sparse +10 goal reward when every episode is hindsight-relabelled, and what does the task definition have to look like for that to work?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 06:30 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done — position and speed tasks learnt; velocity-vector task unsolved (all 19 runs finished)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/her/round{1..6}_20260910/` (one sub-dir per run, `summary.md` per round)
- Configs: `configs/td3/her/*.yaml`; sim configs `configs/new_juggle/tasks/sim_sysid_puck_goal*.yaml`
- Code: `scripts/td3/td3_training_her.py`, `scripts/td3/helper/td3_her.py`, `scripts/td3/helper/her_eval.py`, `airhockey/airhockey_tasks/puck_goal_sparse.py`, `airhockey/airhockey_rewards/goal_task_rewards/puck_goal_sparse_reward.py`; doc `notes/docs/training/her.md`; tests `scripts/td3/tests/test_her_relabel.py`
- Deployable policies: `latest_models/her/{puck_goal_position_hist2,puck_goal_position_hist4,puck_goal_speed_hist2}/`
- Cleanup (2026-09-11): the velocity-vector task, its `box` / `shot` / `intercept_shot` velocity samplers and the per-round variant configs named below were removed from the tree; commit 467da75 has the code and configs exactly as these runs used them (each run dir also keeps its `config.yaml` / `args.yaml`). Kept: `puck_goal_position_sparse` and `puck_goal_position_speed_sparse`, now suite tasks `puck_goal` / `puck_goal_vel` (`configs/td3/tasks/{puck_goal,puck_goal_vel}_{sysid,dr}.yaml`; hist2 variants and the k0 ablation under `configs/td3/her/`).

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_06-30_her-puck-goal-tasks.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e024"></a>

## E024 — 2026-09-09 23:39:00 -05:00 — Paddle PID fit, qualitative: sim-vs-real overlays on the Box2D scene and per-trial errors

Real-vs-sim overlays showed the CMA-ES paddle gains track the real paddle through movement onset, unlike the canonical gains, which lead by about two steps.

**Question:** What do the canonical (kp 9000 / ki 0 / kd 50) and CMA-ES (kp 5496 / ki 5883 / kd 0) replays look like next to the real paddle on the table, trial by trial — and where exactly does each gain set win or lose, rather than only in the aggregate?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 04:39 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Follows: [`2026-09-10_03-39_paddle-pid-cmaes-sysid.md`](../notes/scratch/experiments/2026-09-10_03-39_paddle-pid-cmaes-sysid.md) (the fit)
- Run dir: `sysid/paddle/cmaes_20260909_paddle_motion/overlays/` (gitignored; 81 GIFs + PNGs, 27 condition mosaics, `mosaic_val.png`, `mosaic_all.png`, `per_trial_errors.md/.csv`, `plots/`)
- Code: `scripts/sysid/paddle/overlay.py`, `scripts/sysid/paddle/render_overlays.py`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_04-39_paddle-pid-overlays-per-trial.md).

**Related experiments:** [E022](#e022).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e023"></a>

## E023 — 2026-09-09 22:55:00 -05:00 — Puck relative metric → final displacement error / distance travelled

Redefining the puck metric as final displacement over distance left the fitted (g, γ) unchanged and separated candidates more sharply than the RMS metric.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 03:55 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dir: `sysid/auto_segments/mouse_dataset/sysid/puck/` (stage 2 rerun, seed 0, 20-sample windows)
- Code: `scripts/sysid/helper/puck_dynamics_fit.py` (`score_windows`), `scripts/sysid/run_sysid_pipeline.py`
- Doc: `notes/docs/environments/real-world/sysid/puck-free-flight.md`
- Predecessor: [`2026-09-10_03-20`](../notes/scratch/experiments/2026-09-10_03-20_sysid-normalised-metrics-percentile-validation.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_03-55_puck-final-displacement-metric.md).

**Related experiments:** [E021](#e021).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e022"></a>

## E022 — 2026-09-09 22:39:00 -05:00 — Paddle PID gains refit with CMA-ES on the scripted paddle-motion session (mass fixed, one trial per condition held out)

A CMA-ES refit of the paddle PID gains cut held-out per-step error from 27.0 to 15.2 mm (kp 5496 / ki 5883 / kd 0); it was not promoted to configs.

**Question:** Can a CMA-ES search over (kp, ki, kd) with the paddle mass fixed (`paddle_density` 3000) beat the hand-tuned 2026-05 grid-search gains (kp 9000, kd 50, ki 0) on the per-step position error of a new scripted paddle-motion session, and does the gain hold up on held-out trials?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 03:39 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `sysid/paddle/cmaes_20260909_paddle_motion/` (main), `…_split1/`, `…_split2/` (other held-out trials), `…_delay1/`, `…_delay2/` (latency diagnostic), `sysid/paddle/eval_20260909_reference_gains/` (all gitignored)
- Data: `/data2/air_hockey/vertical_horizontal_diagonal_arc_paddle_motion_20260909_2024` (81 trials = 27 conditions × 3 repeats, `hist_len` 1, recorded 2026-09-09 20:25–20:37 CDT)
- Code: `scripts/sysid/paddle/` (new; doc [`notes/docs/environments/real-world/sysid/paddle-pid.md`](../notes/scratch/experiments/../../docs/environments/real-world/sysid/paddle-pid.md))
- Configs: base `configs/new_juggle/sysid_best_params_hist2.yaml`; fitted copy at `sysid/paddle/cmaes_20260909_paddle_motion/sim_config_fitted.yaml` (not promoted)
- Split: one trial of each of the 27 conditions held out (seed 0) → 54 train / 27 val.
- Replay: reset to the real pose + velocity of row 0, step the recorded actions, compare the
- Metric: mean over trials of the per-trial mean over steps k ≥ 1 of ‖sim − real‖ (mm).

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_03-39_paddle-pid-cmaes-sysid.md).

**Related experiments:** [E020](#e020).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e021"></a>

## E021 — 2026-09-09 22:20:00 -05:00 — Sysid pipeline: normalised metrics, exit-angle error and percentile validation of the searches

Percentile validation showed the puck grid search is meaningful (selection beats 99–100 % of candidates), the side-wall landscape is flat over 0.85–0.95, and end walls remain unresolved.

**Question:** 1. Report the fit errors as a fraction of what was measured (puck: rms / distance travelled; walls: exit-speed error / real exit speed) and select the wall restitution on the relative metric instead of the absolute one. 2. Add the absolute exit-angle error for wall bounces. 3. Check whether the grid search / sweep actually resolves anything: rank the validation error of the selected parameters against the validation error of *every* candidate and compare with the candidates at the 50th / 75th / 90th percentile.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 03:20 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dir: `sysid/auto_segments/mouse_dataset/sysid/` (stage 2 rerun on the sections of the 2026-09-10 01:30 run; seed 0, 20-sample windows)
- Code: `scripts/sysid/helper/fit_validation.py` (new), `helper/puck_dynamics_fit.py`, `helper/wall_restitution_fit.py`, `scripts/sysid/run_sysid_pipeline.py`, `run_full_sysid.py`
- Doc: `notes/docs/environments/real-world/sysid-pipeline.md` ("Did the search do anything?")
- Predecessor: [`2026-09-10_01-30_sysid-train-val-pipeline.md`](../notes/scratch/experiments/2026-09-10_01-30_sysid-train-val-pipeline.md)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_03-20_sysid-normalised-metrics-percentile-validation.md).

**Related experiments:** [E019](#e019).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e020"></a>

## E020 — 2026-09-09 21:49:00 -05:00 — Do Box2D paddle–puck collisions depend on the paddle / puck masses? (real weights: paddle 58 g, puck 13 g)

Box2D paddle–puck collisions depend on the mass ratio only (sim 2.56 vs real 4.46), and the analysis recommended a dedicated paddle–puck sysid instead of changing densities.

**Question:** Real hardware weights: **paddle 58 g, puck 13 g** (ratio **4.46**). Does the Box2D collision model actually care about these numbers, or is the outcome fixed by restitution alone?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 02:49 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (measurement + analysis only — no config or env change made)

**Setup and artifacts (from the writeup header):**

- Configs: `configs/new_juggle/sysid_best_params_hist2.yaml` (canonical, unmodified)
- Code touched: none. Probe scripts were throwaway (scratchpad), reproduced below.
- Related: [`notes/docs/environments/box2d/simulator-essentials.md`](../notes/scratch/experiments/../../docs/environments/box2d/simulator-essentials.md) ·

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_02-49_paddle-puck-mass-ratio.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e019"></a>

## E019 — 2026-09-09 20:30:00 -05:00 — Puck + wall system identification with a train / validation split on the mouse dataset

A train/validation puck and wall sysid pipeline identified g = −0.73, damping 0.11 and side-wall restitution 0.90, while the end walls stayed unidentified.

**Question:** Re-identify puck gravity / damping and wall restitution on automatically harvested sections with recordings held out, instead of the hand-picked segments and in-sample fits used so far.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 01:30 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `sysid/auto_segments/mouse_all100_sections/` (sections) and `.../sysid/` (fit, seed 0, 20-sample windows); `.../sysid_win20`, `.../sysid_win30` (window-length checks, puck only)
- Code: `scripts/sysid/extract_sysid_sections.py`, `scripts/sysid/run_sysid_pipeline.py`, `scripts/sysid/helper/{sysid_dataset,puck_dynamics_fit,wall_restitution_fit}.py`
- Doc: `notes/docs/environments/real-world/sysid-pipeline.md`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_01-30_sysid-train-val-pipeline.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e018"></a>

## E018 — 2026-09-09 20:20:00 -05:00 — Real-robot arcs swept a third of the table: the action is a velocity command, not a displacement

Narrow real-robot arcs were traced to the action acting as a velocity command rather than a displacement, and the open-loop schedule was replaced with closed-loop pure-pursuit tracking.

**Question:** The `--curves` half-arc battery renders as a full-width sweep in Box2D but traces roughly a third of the table on the UR5. Where does the width go, and can the robot arc be widened while keeping 20 timesteps per trial?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 01:20 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (code landed; not yet re-run on hardware)

**Setup and artifacts (from the writeup header):**

- Run dirs (evidence): `data/robot_data_collection/curves_20260909_1953` (real, pre-fix),
- Code: `scripts/robot_data_collection/trial_plan.py`,
- Configs: `configs/robot_data_collection/paddle_motion_config.yaml` (unchanged)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_01-20_arc-width-velocity-command-fix.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e017"></a>

## E017 — 2026-09-09 19:05:00 -05:00 — Automatic trajectory segmentation (free fall / wall / paddle) — tool + 10-trajectory evaluation set

An automatic free-fall / wall / paddle segmentation tool was built and evaluated on 10 trajectories, revealing that the mouse dataset logs puck and paddle in different frames.

**Question:** Can the sysid inputs (puck free-flight clips, wall bounces, paddle impacts) be cut out of raw recordings automatically instead of by hand, and does it work on the shared mouse-teleop dataset (`shared/mouse_state_data_all_new_len_gt130_take100_trim30/trimmed_hdf5`, 100 files)?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-10 00:05 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `sysid/auto_segments/mouse_sample10/` (eval set, gitignored), `sysid/auto_segments/wall_collision_teleop_data0/` (second dataset smoke test)
- Code: `scripts/sysid/segment_trajectories.py`, `scripts/sysid/helper/{trajectory_segmentation,segment_rendering}.py`
- Doc: `notes/docs/environments/real-world/trajectory-auto-segmentation.md`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-10_00-05_auto-trajectory-segmentation-eval.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e016"></a>

## E016 — 2026-09-04 17:19:00 -05:00 — Four-timestep PID-target smoothing (`hist_len: 4`) on the five canonical tasks — worse than `hist_len: 2` on every non-saturated task

Four-step PID-target smoothing (`hist_len: 4`) was worse than `hist_len: 2` on every non-saturated task in both sysid and DR, so it was not recommended as canonical.

**Question:** The five canonical tasks were validated under `hist_len: 2` (2-timestep moving-average low-pass on the PID target). Does moving to `hist_len: 4` — the smoothing setting we want for the real robot — hold up, so it can be adopted as the canonical recipe?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-04 22:19 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/tasks_hist4_20260904/` (hist4, this experiment) · `runs/td3/tasks_20260904/{sysid,dr}/` (hist2 baseline, from [2026-09-04_04-50_five-tasks-new-recipe.md](../notes/scratch/experiments/2026-09-04_04-50_five-tasks-new-recipe.md))
- Configs: `configs/td3/tasks/*.yaml` (TD3 args, **unchanged** from the hist2 baseline) · `configs/new_juggle/tasks/sim_{sysid,dr}_<task>.yaml` (sim configs, flipped to hist4)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-04_22-19_hist4-smoothing-five-tasks.md).

**Related experiments:** [E015](#e015).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e015"></a>

## E015 — 2026-09-03 23:50:00 -05:00 — Five canonical tasks × {sysid, DR} under the 2026-09-04 recipe (q_weight_decay 0, single flat replay buffer, ×10 sparse rewards)

All ten five-task × {sysid, DR} runs learned under the 2026-09-04 recipe, with juggle at 84 (sysid, 1M) and 94 (DR, 2M) versus 55–75 under the old recipe.

**Question:** Does the recipe that fixed the three collapsing sparse tasks — `q_weight_decay: 0`, `single_replay_buffer: true` (one 1M-transition buffer), and ×10 baked into the reach / reach_vel / puck_vel reward classes — train all five canonical tasks, with sysid physics and with ±25 % physics randomization, without hurting juggle and touch?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-04 04:50 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (`touch_dr` was at 1.61M / 2M steps, stable, when this was written; it finishes unattended and the runner writes `summary.md`)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/tasks_20260904/sysid/<task>_sysid`, `runs/td3/tasks_20260904/dr/<task>_dr`
- Configs: `configs/td3/tasks/<task>_{sysid,dr}.yaml`, `configs/new_juggle/tasks/sim_{sysid,dr}_<task>.yaml`
- Supersedes: (as the reference 5-task batch): the `full_nodr_20260903_2252` runs of `2026-09-04_01-05_sparse-task-collapse-diagnosis.md`
- Related: `2026-09-04_01-05_sparse-task-collapse-diagnosis.md` (why the recipe changed)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-04_04-50_five-tasks-new-recipe.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e014"></a>

## E014 — 2026-09-03 20:05:00 -05:00 — Why `paddle_reach_position`, `paddle_reach_position_velocity` and `puck_velocity` collapse to a constant action under the canonical TD3 recipe, and what fixes it

Sparse-task collapse to a constant action was traced to critic weight decay, a frozen success/failure replay split and tiny Q scale, and config-only fixes made reach and reach_vel 100 % successful.

**Question:** With the sparse rewards introduced on 2026-09-03 (+1 on goal / touch, upward puck displacement for `puck_velocity`) the canonical no-DR recipe (`configs/td3/throughput_bench/full/*_nodr.yaml`, 1M steps) learns `touch` (85–90 % success) and `juggle` (return 55–75) but `reach`, `reach_vel` and `puck_vel` end at or below a random policy, with the actor emitting one saturated action for every observation. Why, and what is the smallest change that gives a curve that goes up and stays up?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-04 01:05 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (2 of 18 runs, `reach_x10flat` and `reach_vel_x10flat_nowd_s1`, were at 815k / 850k steps and 100 % success when this was written; they finish unattended)

**Setup and artifacts (from the writeup header):**

- Run dirs: baseline `runs/td3/full_nodr_20260903_2252/{reach,reach_vel,puck_vel,touch,juggle}_nodr`; diagnostics `runs/td3/diag_sparse_20260904/round1{a,b,c}/*`, `runs/td3/diag_sparse_20260904/round2/*`, `runs/td3/diag_sparse_20260904/round3/*`
- Configs: archived next to this note in `2026-09-04_01-05_sparse-task-collapse-diagnosis-configs/{td3,sim}/` (originally `configs/td3/diag_sparse/`, `configs/new_juggle/diag_sparse/`; each run dir also keeps its `args.yaml` / `config.yaml`). The recipe they led to lives in `configs/td3/tasks/` and the reward classes.
- Related: `2026-09-03_04-20_training-throughput-optimization.md` (same trainer, same 5 tasks), commit `d1e75af` (sparse rewards + spawn randomization these runs use)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-04_01-05_sparse-task-collapse-diagnosis.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e013"></a>

## E013 — 2026-09-02 23:20:00 -05:00 — Sim TD3 trainer throughput: profile, re-engineering, old-vs-new sweep over 5 tasks × {DR, no-DR}

Re-engineering the TD3 trainer (CUDA-graph updates, CPU rollout, async eval) raised training-phase throughput from 52.6 to 530 steps/s with learning parity at the tested budget.

**Question:** Where does wall-clock go in `td3_training.py` / `td3_training_dr.py`, and how much faster can the loop run without touching the Box2D env (and with logging cut to what is actually read)?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-09-03 04:20 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done (2026-09-03 ~09:00 UTC)

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/throughput_opt/_work/` (profiling + 60k A/B), `runs/td3/throughput_bench/{old,new}/<task>_<setting>` (sweep)
- Configs: `configs/td3/throughput_bench/*.yaml` (TD3 args, 100k budget), `configs/new_juggle/throughput_bench/sim_{dr,nodr}_<task>.yaml` (sim configs)
- Code: `scripts/td3/td3_training.py`, `scripts/td3/helper/td3_graphed_update.py` (new), `scripts/td3/checkpoint_eval.py` (new), `scripts/td3/helper/{prioritized_replay_buffer,td3_gif_recorder,td3_loop_logging,td3_metrics}.py`, `scripts/td3/extras/throughput_bench.py` (new runner). Canonical write-up: [`notes/docs/training/training-throughput.md`](../notes/scratch/experiments/../../docs/training/training-throughput.md).

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-09-03_04-20_training-throughput-optimization.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e012"></a>

## E012 — 2026-05-20 02:39:00 -05:00 — Can a 2-primitive exploration subset match the canonical 4-primitive DR recipe?

A two-primitive exploration subset matched the four-primitive DR recipe (back-half 84.8 vs 73.5, 2 seeds each, difference not significant).

**Question:** The TD3 exploration-primitive machinery has 4 primitives (stand_still, same_direction, y_aligned, target_position_directional) and takes a lot of code/config surface. Is a small subset — **stand_still + same_direction (random unit direction × uniform magnitude, held 5 steps)** — enough to match the canonical recipe on the zero-shot ±25% physics-DR task?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-20 07:39 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/zeroshot_paramrand/expl_compare/{baseline_seed0,baseline_seed1,simple_seed0,simple_seed1}`
- Configs: baseline = `configs/td3/zeroshot_paramrand/td3_paramrand_pm25.yaml`; simplified = `configs/td3/zeroshot_paramrand/td3_paramrand_pm25_simple_expl.yaml`
- Analysis script: `scripts/analysis/analyze_expl_compare.py` → `runs/td3/zeroshot_paramrand/expl_compare/expl_compare_trajectory.png`
- Trainer: `scripts/td3/td3_training_dr.py`, env `configs/new_juggle/zeroshot_ablations/sim_paramrand_pm25.yaml`, 2M steps.
- Only variable changed: primitive weights. Simplified drops y_aligned + target_position
- Eval: per-checkpoint (25k interval, 79 ckpts/run) `multi_env_eval.json` = 5 fixed

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-20_07-39_simplified-exploration-ablation.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e011"></a>

## E011 — 2026-05-09 19:55:00 -05:00 — Full-network fine-tuning vs CQL-augmented full-FT on warp075_p30 (sim2sim)

Full-network fine-tuning on `warp075_p30` inverted the residual result: CQL α=20 flattened every full-FT cell, while plain low-LR full-FT peaked early and slowly drifted.

**Question:** The residual-RL canonical recipe on `warp075_p30` is **CQL α=20 + actor_updates=2 + N=5** (1M back-half mean 97, peak 170 — see [2026-05-08_02-17_cql-campaign.md](../notes/scratch/experiments/2026-05-08_02-17_cql-campaign.md)). Two questions:

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-10 00:55 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done. Training all 12 cells succeeded; deterministic eval was launched then killed when the headline became clear from partial data (A_baseline/seed0 fully evaluated 10k–370k; both C_cql20 seeds fully or partially evaluated and bit-identical). The remaining 9 cells were not evaluated — the training-curve evidence already discriminates the variants and the partial eval confirms deterministic ≈ training-smoothed (so no surprises expected).

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sim2sim_full_ft_warp075_p30/<cell>/seed{0,1}/`
- Configs: `configs/td3/sim2sim/warp075_p30_full_ft/{A,B,C,D}_*.yaml`
- Source policy: `latest_model/hist2_motion0_v2/training_state.pth` (eval mean 169.72 on source sim)
- Training pipeline launcher: `scripts/smooth_policy/run_warp075_full_ft_campaign.sh`
- Eval pipeline launcher: `scripts/smooth_policy/eval_warp075_full_ft_campaign.sh`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-10_00-55_full-ft-cql-on-warp075.md).

**Related experiments:** [E009](#e009).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e010"></a>

## E010 — 2026-05-09 13:50:00 -05:00 — Zero-shot sim2real ablation extension (500k → 700k) + new `no_obs_delay_randomization`

Extending the zero-shot ablations to 700k steps raised 8 of 11 continuations (means 88–122), and the new `no_obs_delay_randomization` trained normally to 90.

**Question:** Two things in one sweep, both motivated by the 500k results ([2026-05-05_17-38_zero-shot-sim2real-ablations.md](../notes/scratch/experiments/2026-05-05_17-38_zero-shot-sim2real-ablations.md)):

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-09 18:50 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: 12/12 trained at 700k (exit 0). Ready for sim2real handoff.

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/zeroshot_ablations_700k/<name>/seed0/` (500k originals at `runs/td3/zeroshot_ablations/...` left untouched)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-09_18-50_zeroshot-ablations-700k.md).

**Related experiments:** [E002](#e002).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e009"></a>

## E009 — 2026-05-07 21:17:00 -05:00 — 12-hour CQL recipe campaign on `warp075_p30`-family targets

A 20-cell CQL campaign made `actor_updates_per_iteration=2` canonical (=4 at warp 0.10), reaching a 1M end mean of 117 on the mild p10 target.

**Question:** The 2026-05-07 follow-up established CQL α=20 alone as the canonical recipe on `sim2sim_warp075_p30` (1M back-half mean 95, peak 154.8, +47 above zs). Now: (1) does the recipe transfer cleanly across milder/harder targets in the same family? (2) what's the actual sweet spot in CQL strength × UTD on the canonical env?

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-08 02:17 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done — all 20 cells (12 × 300k Phase A+B + 4 × 1M Phase C + 4 × 1M Phase D). Headline: **actor_updates_per_iteration=2 is the new canonical hyperparameter** (actor=4 for harder envs). Best result: actor=2 on env_mild_p10 → 800k-1M mean **117** (zs+68), peak 177.

**Setup and artifacts (from the writeup header):**

- Source policy: `latest_model/hist2_motion0_v2/model.pth` (untouched)
- Run dirs: `runs/td3/sim2sim_redesign/residual_warp075_p30/<name>/seed0/`
- Configs: `configs/td3/sim2sim/warp075_p30_residual/{phaseA,phaseB}_*.yaml`
- Logs: `notes/scratch/sim2sim_redesign_logs/campaign/<name>.log`
- Launcher: `scripts/smooth_policy/run_warp075_campaign.sh <gpu_id>`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-08_02-17_cql-campaign.md).

**Related experiments:** [E007](#e007).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e008"></a>

## E008 — 2026-05-07 16:30:00 -05:00 — Residual-RL recipes on the new canonical sim2sim target (`warp075_p30`)

On `warp075_p30`, CQL α=20 alone plateaued at 95 mean return over 800k–1M steps (zero-shot + 47, peak 155), while BC stacking, N=10 and exploration all hurt.

**Question:** Re-validate the previous-era recipes (raw/CQL/exploration variants) on the new **trainable** sim2sim target identified in [`2026-05-07_15-48_sim2sim-target-redesign.md`](../notes/scratch/experiments/2026-05-07_15-48_sim2sim-target-redesign.md). Round 1 covers the two big considerations the user flagged:

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-07 21:30 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done. Round 1 + Round 2 + 1M extension all landed. Headline: **CQL α=20 alone is the recipe; @ 1M, back-half mean 95 with band lower edge 75 (zs+27 sustained); peak 154.8 (3.2× zs).**

**Setup and artifacts (from the writeup header):**

- Target: `configs/new_juggle/sim2sim_warp075_p30.yaml` (paddle −30% mass-preserved + sine-y warp 0.075)
- Source policy: `latest_model/hist2_motion0_v2/model.pth`
- Run dirs: `runs/td3/sim2sim_redesign/residual_warp075_p30/redesign_{raw,cql,cql_lite,cql_full}/seed0/`
- Configs: `configs/td3/sim2sim/warp075_p30_residual/redesign_*.yaml`
- Logs: `notes/scratch/sim2sim_redesign_logs/round1/redesign_*.log`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-07_21-30_residual-on-warp075-p30.md).

**Related experiments:** [E007](#e007).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e007"></a>

## E007 — 2026-05-07 10:48:00 -05:00 — Sim2sim target redesign: warp-based perturbation for trainable + mismatched env

A warp-based sim2sim target redesign passed the trainability bar in all four warp075 cells, and `warp075_p30` (zero-shot 48, peak 113) replaced paddle50 as the big-gap target.

**Question:** The previous sim2sim target (`sim2sim_combined.yaml`, paddle50) stacked many perturbations (paddle −50%, action delay newly enabled, restitutions reduced, wall cone widened, pid softer, hist_len 2→4) and turned out to be **structurally untrainable from scratch** (peak 84 mean 47 at 3.85M, per `from_scratch_5M_bigger_net`). That makes residual-RL gains on it unfalsifiable — if from-scratch can't reach a sensible asymptote, "improvement over zs" has no upper bar to hit.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-07 15:48 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done. All 4 Phase-2 trainability cells passed (peak ≥ 100). Recommended canonical target: **`warp075_p30`** (paddle −30% + warp 0.075, zs=48, peak 112.6, end-window mean 70).

**Setup and artifacts (from the writeup header):**

- Source policy: (untouched): `latest_model/hist2_motion0_v2/model.pth`
- Sim configs: `configs/new_juggle/sim2sim_warp075_p{00,10,20,30}.yaml`
- Training configs: `configs/td3/sim2sim/warp075_trainability/td3_warp075_p{00,10,20,30}.yaml`
- Run dirs: `runs/td3/sim2sim_redesign/warp075_p{00,10,20,30}/seed0/`
- Logs: `notes/scratch/sim2sim_redesign_logs/p{00,10,20,30}.log`
- Sweep harness: `notes/scratch/sim2sim_warp_paddle_zs_sweep.py`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-07_15-48_sim2sim-target-redesign.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e006"></a>

## E006 — 2026-05-07 04:13:00 -05:00 — CQL sweep on residual fine-tune (post-Polyak-fix collapse rescue, attempt #2)

CQL α=20 with N=5 and residual scale 0.15 stopped the residual fine-tune collapse (1M back-half mean 68 ≈ zero-shot, peak 124) and became the post-fix mechanism.

**Question:** The BC sweep showed BC at any λ either drifts (λ ≤ 0.1) or pins residual to zero (λ ≥ 0.5). Mechanism diagnosis: BC penalizes the actor, but the underlying problem is **Q-overestimation** (`§8.13`-instrumented: Q1_task_mean grows 2.6–4× over training). BC is a fixed-magnitude penalty, while policy-gradient grows with Q — so BC's relative pressure decays, and any λ light enough to allow learning is light enough to allow drift.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-07 09:13 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done. CQL is the post-fix winning mechanism. `α=20, N=5, residual_scale=0.15` is the best single-seed 1M recipe so far (900k-1M mean 68; 700-900k band [60, 92]). 4-cell stacking sweep (CQL+BC, CQL+twin, CQL+N=10) was killed at 0-300k by user request — partial signal: BC hurts, N=10 converges fastest, twin matches α=20 alone. See "Cross-method holistic comparison" section at the bottom for the full picture.

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sim2sim/post_polyak_fix_1M/fix_cql_alpha{01,1,5}/seed0/`
- Configs: `configs/td3/sim2sim/paddle50/post_polyak_fix/fix_cql_alpha{01,1,5}.yaml`
- Launcher: `bash scripts/smooth_policy/run_post_polyak_fix.sh <gpu> _cql`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-07_09-13_cql-residual-sweep.md).

**Related experiments:** [E005](#e005).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e005"></a>

## E005 — 2026-05-06 22:48:00 -05:00 — TD3+BC sweep on residual fine-tune (post-Polyak-fix collapse rescue)

After every post-fix 1M residual cell collapsed to 30–45 return, a TD3+BC (`residual_action_l2`) rescue sweep was launched; the writeup was left in flight.

**Question:** The 2026-05-06 post-Polyak-fix 1M sweep showed **all 5 cells collapse to ~30–45 by 700k**, well below the paddle50 zero-shot baseline (~67.5). The Polyak fix exposed the residual-drift mechanism that had been mitigated by frozen targets in the v25–v30 era. None of the cells satisfied any of the 4 acceptance criteria from the parent doc (above-zs floor, no cliff, reasonable band width, mean-above-zs).

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-07 03:48 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: in-flight

**Setup and artifacts (from the writeup header):**

- Supersedes: nothing — this is the first follow-up to
- Run dirs: `runs/td3/sim2sim/post_polyak_fix_1M/fix_td3bc_lam{05,1,2}/seed0/`
- Configs: `configs/td3/sim2sim/paddle50/post_polyak_fix/fix_td3bc_lam{05,1,2}.yaml`
- Launcher: `bash scripts/smooth_policy/run_post_polyak_fix.sh <gpu_id> _bc`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-07_03-48_td3bc-residual-sweep.md).

**Related experiments:** [E003](#e003).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e004"></a>

## E004 — 2026-05-06 21:05:00 -05:00 — Sim2sim puck-observation sine y-warp — implementation, no rollouts yet

A sine y-warp of the puck observation was implemented and wired as a third sim2sim perturbation; no rollouts were run in this entry.

**Question:** Build a sim2sim target where adaptation success is a credible proxy for real-world adaptation. Three perturbations need to be present together so that no single class of error dominates:

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-07 02:05 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: implementation landed; awaiting first rollout (zero-shot eval + residual fine-tune)

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-07_02-05_sim2sim-puck-obs-warp.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e003"></a>

## E003 — 2026-05-06 13:29:00 -05:00 — Post-Polyak-fix rerun: which v25–v30 paddle50 residual findings survive a working bootstrap?

Rerunning the v25–v30 paddle50 residual claims after the Polyak fix inverted the Maxmin-N result (N=2 ≥ N=10 ≥ N=5) while UTD-1 and "exploration hurts" survived, on single seeds.

**Question:** Earlier today we discovered that all paddle50 residual configs from `v25_q_updates1` through `v30_explore_lite` (i.e. the entire late-cycle big-gap residual sweep that the recipe doc names as canonical) had `q_updates: 1` paired with `target_network_frequency: 2`. The Polyak-averaging gate was `(q_update_idx + 1) % target_network_frequency == 0` against an inner-loop index that resets every cycle, so for these configs the modulo never hits zero and **target networks never updated** for the full training run.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-06 18:29 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: 300k pass done; 1M extension done for 4/5 (`fix_v30_lite_1M` still running ~67k of 1M). All four finished cells **fail** every acceptance criterion — back-half collapses to 30–45 vs zs ≈ 67.5. Follow-up TD3+BC sweep launched 2026-05-07 03:48 UTC: see [`2026-05-07_03-48_td3bc-residual-sweep.md`](../notes/scratch/experiments/2026-05-07_03-48_td3bc-residual-sweep.md).

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/sim2sim/post_polyak_fix/<name>/seed0/`
- Configs: `configs/td3/sim2sim/paddle50/post_polyak_fix/`
- Launcher: `scripts/smooth_policy/run_post_polyak_fix.sh <gpu_id>`
- Logs: `notes/scratch/post_polyak_fix_logs/`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-06_18-29_post-polyak-fix-rerun.md).

**Related experiments:** [E005](#e005).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e002"></a>

## E002 — 2026-05-05 12:38:00 -05:00 — Zero-shot sim-to-real ablation sweep (paper §Ablations:zeroshot)

All 12 zero-shot sim2real ablations trained to 500k steps; 11 reached 73–116 rolling return (baseline 81) while `no_obs_delay` flatlined at 17 because of an env coupling.

**Question:** For the CoRL-2026 paper §Ablations:zeroshot, train one policy per domain-randomization knob removed (or sysid replaced) and measure how the resulting policy transfers to the real robot. The actual transfer test happens on a separate machine; this writeup covers training only.

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-05 17:38 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: training done (12/12, exit 0); awaiting sim2real transfer on user's other machine. **`no_obs_delay` flatlined — see results.**

**Setup and artifacts (from the writeup header):**

- Run dirs: `runs/td3/zeroshot_ablations/<name>/seed0/`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-05_17-38_zero-shot-sim2real-ablations.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).

<a id="e001"></a>

## E001 — 2026-05-04 21:55:00 -05:00 — Retrain hist2_motion0 on the latest collision-randomization sim

Retraining hist2_motion0 on the collision-randomization sim reached a best checkpoint of 169.7 mean return (prior 148.1), and it was promoted to the sim-to-real source policy.

**Question:** The model at `latest_model/hist2_motion0/` was the source policy for all sim2sim and sim2real residual-RL work, but it was trained on a sim that lacked the latest collision randomization knobs (paddle-puck strength, paddle-puck direction, wall direction). Going forward we want a base policy trained on the up-to-date source sim (`sysid_best_params_hist2.yaml`, which has all those randomizations enabled).

**Timing and status:** Backfilled on 2026-11-27. The timestamp is the writeup's file-name time (2026-05-05 02:55 UTC, the convention of the dated-file system), converted to America/Chicago; it is a recording milestone, not a measured run start or end. Status as recorded: done

**Setup and artifacts (from the writeup header):**

- Supersedes: prior `latest_model/hist2_motion0/` (trained on a sim that did NOT have paddle-puck strength/direction or wall-direction randomization). `runs/td3/hist_motion_collision/hist2_motion0/checkpoint_975000/` was a closer match (same sim) but weaker peak (148.08 vs new 169.72).
- Run dir: `runs/td3/hist_motion_collision/hist2_motion0_v2/seed0/`
- Config: `configs/td3/td3_hist2_motion0_v2.yaml`
- Promoted to: `latest_model/hist2_motion0_v2/`

No plot is versioned for this experiment; any figures named in the writeup live in gitignored run directories that are not part of the repository.

**Details:** full methods, results and conclusions in the [writeup](../notes/scratch/experiments/2026-05-05_02-55_hist2-motion0-v2-retrain.md).

**Related task:** none recorded (predates the agent logbook's reconstructed range).
