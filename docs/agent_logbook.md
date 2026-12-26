# Agent logbook

Substantive agent tasks in this repository, newest first: what was asked, what was done and decided, what was delivered, how it was validated, and what is left. Experiments that a task ran or analyzed are recorded in the [experiment logbook](experiment_logbook.md) and linked from each task. Maintenance rules are in [`AGENTS.md`](../AGENTS.md).

**Timezone.** Timestamps use America/Chicago with an explicit numeric offset (−05:00 until 2026-11-01, −06:00 after).

**Provenance.**

- **A022 onward** are recorded live.
- **A012–A021** were migrated on 2026-11-27 from the former `notes/docs/agent-logbook.md`, which Codex kept from 2026-11-22 to 2026-11-23 in UTC. Their content is unchanged apart from layout and the conversion from UTC.
- **A001–A011** are reconstructions made on 2026-11-27 from the commits on the `fb` line after `main` (`4216d0b`, 2026-09-19) that added experiment writeups or documentation. Their timestamps are the commit author times, which mark when the work was recorded, not when it started. The original prompts and agent identities were not recorded, so the scope is inferred from the commit and its writeups.
- **Not covered:** commits before 2026-09-19 (their experiments are E001–E031 in the experiment logbook), and the real-robot code commits from 2026-09-19 to 2026-10-19, which add no writeup or documentation.

## Table of contents

- [A029 — Run the paired FB puck-goal reward evaluation](#a029)
- [A028 — Submit two compiled full-history FB runs](#a028)
- [A027 — Check feasibility of four-GPU FB training](#a027)
- [A026 — Show FB rollouts at the pause](#a026)
- [A025 — Pause the FB runs and speed up the FB update without algorithmic changes](#a025)
- [A024 — Recover the FB runs from the home-quota failure and record cluster quotas](#a024)
- [A023 — Launch FB from-scratch training on the UT A40 cluster](#a023)
- [A022 — Adopt the research-logbook conventions](#a022)
- [A021 — Document and publish the FB work](#a021)
- [A020 — Render 300k GIFs and resume FB training](#a020)
- [A019 — Compare 10k and 300k reward inference](#a019)
- [A018 — Stop FB trainers and run 300k inference](#a018)
- [A017 — Live FB training status](#a017)
- [A016 — Prepare the 50M sbatch continuation](#a016)
- [A015 — Adopt 300k reward-z samples](#a015)
- [A014 — FB latent inference convergence](#a014)
- [A013 — Resume FB trainers on allocation 1159444](#a013)
- [A012 — FB status check and first logbook setup](#a012)
- [A011 — FB puck-goal grid, 50M fast trainer and Slurm tooling (reconstructed)](#a011)
- [A010 — Current-observation backward FB model (reconstructed)](#a010)
- [A009 — Online FB training on the real-plant sim (reconstructed)](#a009)
- [A008 — New-sim from-scratch policies (reconstructed)](#a008)
- [A007 — Real-plant "new sim" and its policies (reconstructed)](#a007)
- [A006 — Strike shaping and opt-in edge-velocity fix (reconstructed)](#a006)
- [A005 — Juggling ceiling final recipe (reconstructed)](#a005)
- [A004 — Original-sensing sustained juggling (reconstructed)](#a004)
- [A003 — Sustained and clean juggling experiments (reconstructed)](#a003)
- [A002 — Sim2real gap diagnosis: camera lag and fine-tuning (reconstructed)](#a002)
- [A001 — Real-rollout gap sources and occlusion map (reconstructed)](#a001)

<a id="a029"></a>

## A029 — 2026-11-30 22:41:48 -06:00 — Run the paired FB puck-goal reward evaluation

Implemented and ran a paired puck-goal grid evaluation of the three paused full-history FB policies.

**Scope:** Infer latents for sparse and Gaussian potential rewards at 25 upper-half puck targets and compare them on 100 shared starts, with a juggling control.

**Work and decisions:** Added a CPU evaluator that uses full continuation replay for transition rewards and reuses the existing grid and post-contact scoring helpers. Staged the three checkpoints from the durable store to node-local temporary storage. Ran the frozen policies with three CPU workers.

**Deliverables:** [E070](experiment_logbook.md#e070), its heatmaps and detailed report, and a durable bundle containing the exact starts, latent vectors and all 15,300 episode outcomes.

**Validation:** Confirmed initial observations and physical spawn states reproduce across resets, and checked the center-goal latents against upstream inference. Reconstructed all goal scores from the episode records and checked completeness and uniqueness. The FB test suite had 28 passes. Two existing CUDA compile tests failed while trying to invoke `nvcc` on the evaluation host.

**Unresolved work:** The comparison covers the three paused checkpoints. The newer 50M training jobs were still running during the evaluation.

**Related experiment:** [E070](experiment_logbook.md#e070).

<a id="a028"></a>

## A028 — 2026-11-30 15:08:05 -06:00 — Submit two compiled full-history FB runs

Submitted two fresh full-history FB seeds as Slurm array tasks `139269_0` and `139269_1`, each with one A40.

**Scope:** Train two seeds to 50M environment steps with domain randomization disabled.

**Work and decisions:** Used seeds 0 and 1, the existing real-plant scratch recipe, and `compile_update: true`. Chose 4 CPUs, 12 GB RAM and 40 h per task based on the single-GPU benchmark. Set the partition to `mll` because `/datastor2` was unavailable on the submission host and mounted on the verified `mll` node. Created and submitted the bundle from that node.

**Deliverables:** Slurm array `139269` and config snapshots, commands and logs in `/datastor2/mrudolph/air-hockey-rl-runs/fb/full_compiled_20261130/`.

**Validation:** The submission script passed `bash -n`. `squeue` confirmed both tasks request one GPU and were pending on priority immediately after submission.

**Unresolved work:** Training startup, sustained throughput and final results remain to be observed. No automatic continuations were submitted.

**Related experiment:** [E069](experiment_logbook.md#e069).

<a id="a027"></a>

## A027 — 2026-11-30 15:05:06 -06:00 — Check feasibility of four-GPU FB training

The existing FB trainer cannot use four GPUs for a single policy, so the two requested jobs were not submitted.

**Scope:** Two fresh full-history seeds, each to 50M environment steps on four GPUs, with domain randomization disabled.

**Work and decisions:** Inspected the fast trainer, Slurm launcher and upstream MetaMotivo loss. The trainer places the learner and replay on one CUDA device. The FB and backward orthonormality losses use pairwise terms across the full batch, so averaging gradients from four independent local losses changes the objective.

**Deliverables:** Feasibility findings and launch blocker recorded at write-up time.

**Validation:** Source inspection only. No jobs or benchmarks ran.

**Unresolved work:** Implement and validate a distributed learner that retains the cross-device pairs, then measure four-GPU throughput against the compiled baseline before using it for production training.

**Related experiment:** [E068](experiment_logbook.md#e068) provides the single-GPU throughput baseline.

<a id="a026"></a>

## A026 — 2026-11-30 13:50:00 −06:00 — Show FB rollouts at the pause

Claude Code collected juggle, touch and reach rollouts from all six paused FB runs. It recorded them with their evaluation scores in E067, committed and pushed `fb`, and put the full set on a page.

**Scope:** "I would like to see some rollouts of the FB policies right now on juggling, and touching, and reaching." Then: "document this and commit and push. This node is expiring in 30 minutes."

**Work and decisions:**

- **No new rollouts.** The trainer already records two GIF episodes per task at every 250k-step evaluation, so no new rollouts were run. The clips come from each run's last checkpoint evaluation (27.75M–29.5M steps).
- **Format.** The GIFs total about 170 MB, so the 36 clips were re-encoded as animated WebP (16 MB).
- **Versioned.** Four clips are in the repo under `docs/assets/experiments/E067/`.
- **Durable copies.** All 36 clips, plus `meta.json` with the per-run evaluation scores, are in the bundle under `rollouts_at_pause/`. The speed-study scripts and results from [A025](#a025) are in the bundle under `speed_study_20261130/`, because the scratchpad is node-local.

**Deliverables:** The [E067](experiment_logbook.md#e067) status update with the scores table and clips, pushed to `origin/fb`. A private artifact page with all 36 clips and their scores: <https://claude.ai/artifact/AFgDHooQAd4WdKtMFgdnQg>. It is visible only to the owner unless shared.

**Validation:** The logbook link check passed.

**Unresolved work:** The runs are still paused. Resuming with `compile_update: true` ([E068](experiment_logbook.md#e068)) waits on the user's choice of 3 or 6 GPUs. (Correction: the user committed the `slurm-cluster/` skill edit in `../agent-skills` themselves, as `08d5ffe`.)

**Related experiment:** [E067](experiment_logbook.md#e067).

<a id="a025"></a>

## A025 — 2026-11-30 13:35:00 −06:00 — Pause the FB runs and speed up the FB update without algorithmic changes

Claude Code paused the six FB runs, fixed the sbatch signal bug that cost them their pause checkpoints, and made the FB update 2.4× faster by compiling it with `torch.compile` (opt-in flag).

**Scope:** "Pause training, it's taking too long." Then: speed up training "making no algorithmic changes": a different torch backend or compile, a faster simulator, or parallelism; "let's explore what is possible."

**Work and decisions:**

- **Pause.** Cancelled continuations 135242 and 135243, then sent `scancel --signal=TERM --full 135241`. The runs were killed without saving, because the wrapper subshell, not the trainer, received the signal. Fixed `fb_array.sbatch` (`exec` the trainer), tested the path locally with a stub trainer, and documented how to pause. Details in [E067](experiment_logbook.md#e067).
- **Profiling.** The GPU update takes about 80 % of each step, and fused Adam takes 43 % of the update. The simulator is a minor share. Details in [E068](experiment_logbook.md#e068).
- **Change.** `FastFBUpdate(compile=True)` and `--compile-update` (default off):
  - the five network modules go through Inductor `max-autotune-no-cudagraphs`;
  - each `Adam.step` goes through `torch.compile`, with `fused` and `foreach` cleared;
  - the modules are compiled only for CUDA-graph capture and set back to eager afterwards, so evaluation, reward inference and export are unchanged.
- **Rejected.**
  - Whole-update compile (fails during graph capture).
  - Async collection and vectorized environments (they change the algorithm).
  - Simulator rewrite (small gain, and touches `airhockey/`).

**Deliverables:** The code, the test `test_compiled_graph_update_matches_eager`, [E068](experiment_logbook.md#e068) with its plot, and a speed section in [`fb-ut-slurm.md`](../notes/docs/training/fb-ut-slurm.md#speed). pytest was installed into `.venv`.

**Validation:** `pytest scripts/fb/tests`: 30 passed. An 8k-step end-to-end trainer run with `--compile-update` completed two evaluations, two checkpoints and the policy exports. The 300 s resume benchmarks are in E068.

**Unresolved work:** The runs are paused at 27.75M–29.5M steps. About 21M steps remain per run: roughly 14.5 h at 2 runs per GPU compiled (3 GPUs), or 10.6 h at 1 run per GPU (6 GPUs). They need a resubmit with `compile_update: true` added to the bundle's config snapshots, which waits on the user's go-ahead. The compiled runs are not bit-identical to the eager path.

**Related experiment:** [E068](experiment_logbook.md#e068), [E067](experiment_logbook.md#e067).

<a id="a024"></a>

## A024 — 2026-11-28 10:40:00 −06:00 — Recover the FB runs from the home-quota failure and record cluster quotas

Claude Code found that all six FB runs from [A023](#a023) had died of a full home quota. It moved the bundle to `/datastor2`, relaunched the runs from their last checkpoints, and wrote the per-user disk quotas of the mll A40 cluster into the `slurm-cluster` skill and the repo docs.

**Scope:** The user asked for status. After seeing the failure, they said "move those runs to /datastor2/mrudolph some where", approved three follow-ups (clean up partial checkpoints and resume, update the logbooks, fix the disk advice in `fb-ut-slurm.md`), and asked for a quota note in `../agent-skills`: about 300 GB on `/scratch`, about 20 GB in home, and no quota on `/datastor1`, `/datastor2` or `/datashelf1`.

**Work and decisions:**

- **Diagnosis.** `sacct` showed 134498 failed at about 2 h 04 min, and 134499 and 134500 failed within seconds. Every `status.json` reads `Disk quota exceeded`. The runs themselves took only about 6.6 GB, so the rest of the 20 GB home quota was already used by other files. The A023 pilot measured disk size against free space reported by `df` (TBs on the home filesystem), not against the quota.
- **Move.** `rsync -a` of the whole `~/air-hockey-rl-runs` (6.8 GB) to `/datastor2/mrudolph/air-hockey-rl-runs`, then a comparison of the file list and sizes, then the source was deleted and replaced with a symlink, so old absolute paths still resolve. `runs/fb/scratch_20261127` now points straight at `/datastor2`.
- **Checkpoint check.** Every `step_*` checkpoint has all ten files and `COMPLETE` (0.34 GB at 1.25M steps). Deleted the half-written `full_s2/checkpoints/.saving_89af…`.
- **Relaunch.** `prepare.py` refuses an existing bundle, so the bundle got a one-off `resubmit_20261128.sh` with the same resources (3 tasks, 2 runs per A40, 4 CPU / 16 GB) and a 3-day array plus two 1-day `afterany` continuations. Jobs **135241**, **135242**, **135243**.
- **Docs.** [`fb-ut-slurm.md`](../notes/docs/training/fb-ut-slurm.md) now recommends `/datastor2` with measured checkpoint sizes, and explains how to resubmit a failed chain on an existing bundle. Updated the `prepare.py` example and the pointer in `CLAUDE.md`.
- **Skill.** `../agent-skills/slurm-cluster/SKILL.md`: the Filesystems table gained a per-user quota column. Added a "quotas, not `df`" note with this failure as the example, and added a disk check to the sizing step of the launch checklist. Advice to stage data in home now says `/scratch`.

**Deliverables:** Bundle on `/datastor2`, jobs 135241–135243, the dated status update in [E067](experiment_logbook.md#e067), and the doc and skill edits above.

**Validation:** The rsync comparison matched. A checkpoint inventory found no missing files. `squeue` shows 135241 pending on priority and 135242–135243 pending on their dependency. The relaunched runs had not started when this entry was written, so resuming at 1.25M on `/datastor2` is not yet confirmed. The link check was run after these edits.

**Unresolved work:** Confirm the runs resume from 1.25M / 1.0M and keep about 170 steps/s with outputs on `/datastor2` (the skill records NFS write stalls there for another project). Check memory with `job_efficiency.sh 135241` once the replay buffers fill. Nothing is committed: neither this repo nor `../agent-skills`, where `slurm-cluster/` is untracked.

**Related experiment:** [E067](experiment_logbook.md#e067).

<a id="a023"></a>

## A023 — 2026-11-27 15:18:00 −06:00 — Launch FB from-scratch training on the UT A40 cluster

Claude Code set up FB training on the UT Slurm cluster and launched six from-scratch 50M-step runs as array 134498 with two chained continuations, after a pilot and an end-to-end sbatch smoke test.

**Scope:** "Launch some training jobs for FB from scratch on this cluster with a sbatch job." The user gave no run count and no job cap. Claude chose full and current backward × seeds 0–2 (6 runs on 3 GPUs; the user already had 3 running jobs). Sizing and job rules follow the `slurm-cluster` skill.

**Work and decisions:**

- **Dependencies.** Installed Metamotivo editable from `../metamotivo` into `.venv`; it added `metamotivo 0.1.2` and `safetensors 0.8.0`, and torch was unchanged.
- **Configs.** Added `configs/fb/fb_scratch_{full,current}_50M.yaml`: the 50M configs with no warm start and with `resume_latest`.
- **Launcher.** Wrote [`scripts/fb/ut_slurm/fb_array.sbatch`](../scripts/fb/ut_slurm/fb_array.sbatch) (runs stacked per GPU, a log and exit code per run, SIGTERM forwarding) and [`scripts/fb/ut_slurm/prepare.py`](../scripts/fb/ut_slurm/prepare.py), which writes a bundle with the task file, manifest, submit-once `submit.sh` and `afterany` continuations.
- **Disk.** `/scratch/cluster/mrudolph` had 8.8 GB free, so outputs go to `/u/mrudolph/air-hockey-rl-runs/`.
- **Pilot.** Two runs on this session's A40 ran at 167 steps/s each. They are CPU-bound (3 % GPU), so the request is 2 runs per GPU, 4 CPU / 16 GB. 50M steps take about 83 h, more than the 72 h limit, hence the continuations.

**Deliverables:** Jobs 134498 (main array, 3 tasks), 134499 and 134500 (continuations). The doc [`fb-ut-slurm.md`](../notes/docs/training/fb-ut-slurm.md) and a `CLAUDE.md` pointer.

**Validation:**

- `bash -n` on the sbatch script.
- Pilot runs completed with checkpoints and GIFs.
- Smoke array 134495 (8-minute limit) paused both runs at 30,064 steps with checkpoints. Continuation 134496 resumed them with full replay and completed at 40,000 steps, exit 0.
- After submission, the dependencies showed `afterany` (unfulfilled), all 3 tasks started, all 6 W&B runs initialized, and all 6 runs logged finite metrics at 10k steps.
- W&B logging and memory at a full 1M replay buffer were not exercised by the smoke test.

**Correction 2026-11-28:** The output location was wrong. Home has a quota of about 20 GB, so all runs failed after about 2 h. Recovery is in [A024](agent_logbook.md#a024).

**Unresolved work:** Monitor the runs to completion, check peak memory with `job_efficiency.sh 134498`, and add a result entry and plot to [E067](experiment_logbook.md#e067). The launcher files are not committed; nothing was committed or pushed in this task. The pilot and smoke outputs (`/u/mrudolph/air-hockey-rl-runs/fb/{pilot,smoke_sbatch,smoke_cfg}_20261127`) can be deleted.

**Related experiment:** [E067](experiment_logbook.md#e067).

<a id="a022"></a>

## A022 — 2026-11-27 15:00:00 −06:00 — Adopt the research-logbook conventions

Claude Code (heading time approximate: the backfill was generated at 14:53 and the edits finished shortly after 15:00) moved the repository onto the user's `research-logbooks` skill conventions: `docs/experiment_logbook.md` (E001–E066 backfilled), this agent logbook (A001–A021), `AGENTS.md` maintenance rules, and updated pointers.

**Scope:** "Look at ../agent-skills and update the docs and things with that information", consistent with how the user likes experiment and agent logbooks (skills `research-logbooks` and `slurm-cluster`). No experiments.

**Work and decisions:**

- **Experiment logbook.** Backfilled one entry per dated write-up in `notes/scratch/experiments/` (66), newest first. Timestamps are the file-name UTC times converted to America/Chicago, labeled as recording milestones. Summaries are paraphrased from the write-up and `INDEX.md`; the question and setup are copied from the write-up. Only versioned figures are embedded (6 entries).
- **Agent logbook.** Migrated the 10 Codex entries and reconstructed 11 tasks from the post-`main` commits that added write-ups, labeled as reconstructions.
- **Write-up location.** The old write-ups stay where they are, because dozens of docs link to them. They are declared frozen, and new detailed write-ups go in `docs/experiments/`.
- **Rules.** The maintenance rules live in a new `AGENTS.md`, which is read by Codex and imported into `CLAUDE.md` with `@AGENTS.md`. `README.md`, `docs/README.md`, `docs/caveats.md`, `notes/docs/index.md` and `sysid-pipeline.md` were repointed, and the old `notes/docs/agent-logbook.md`, `INDEX.md` and the experiments `README.md` were marked moved or frozen.

**Deliverables:** [`experiment_logbook.md`](experiment_logbook.md), this file, [`AGENTS.md`](../AGENTS.md), [`docs/experiments/README.md`](experiments/README.md), and the edits listed above.

**Validation:** A script checked relative links and images, anchors, ID uniqueness, TOC coverage and order, and the heading timestamp format in both logbooks and the edited docs. The two dangling links inherited from the original write-ups (to files never committed) were turned into plain text. No code tests were run, since only prose changed.

**Unresolved work:**

- `scripts/td3/juggle_iterations.py` and `scripts/td3/juggle_original_sensing.py` still auto-write notes into the frozen `notes/scratch/experiments/`; they are finished campaigns and were left alone.
- Agent tasks before 2026-09-19 were not reconstructed.
- Nothing was committed.

<a id="a021"></a>

## A021 — 2026-11-23 11:47:00 −06:00 — Document and publish the FB work

Codex documented GIF generation, 300k-sample training and FB exploration, then committed and pushed the session's work to `origin/fb` as `903926f`.

**Scope:** Document GIF generation, 300k-enabled training, and exploration; commit and push the work.

**Work and decisions:** The canonical docs explain how training explores (a random spherical z plus action noise) and how evaluation differs (a deterministic, reward-inferred z). Codex also added a versioned 12-GIF gallery, the 300k defaults, the convergence analysis and its results, the controlled reward comparison, and the agent and experiment handoffs from the session.

**Deliverables:** Commit `903926f`. [GIF gallery](assets/fb-300k/README.md), [`notes/docs/training/fb-50m.md`](../notes/docs/training/fb-50m.md).

**Validation:** CPU FB tests: 7 passed, 2 CUDA cases skipped, plus one upstream pytest-plugin deprecation warning. The gallery and training-document links resolved, and the `git diff` whitespace check passed. The remote `fb` branch had no new commits.

**Unresolved work:** Training continued on allocation 1159444.

**Related experiments:** [E063](experiment_logbook.md#e063), [E064](experiment_logbook.md#e064), [E065](experiment_logbook.md#e065), [E066](experiment_logbook.md#e066).

<a id="a020"></a>

## A020 — 2026-11-23 10:31:00 −06:00 — Render 300k GIFs and resume FB training

Codex rendered 12 performance GIFs from the saved 300k latents and restarted both 50M trainers with 300k inference loaded.

**Scope:** Render 300k-inference performance GIFs, then continue training; explain exploration.

**Work and decisions:** Codex rendered the 12 GIFs from the saved task latents and checked that the frames were animated. It then restarted the full and current trainers on 1159444 from 29,621,664 / 29,966,976 steps, as PIDs 503624 / 503625.

**Deliverables:** [`docs/assets/fb-300k/`](assets/fb-300k/README.md), [writeup](../notes/scratch/experiments/2026-11-23_16-31_fb-300k-gifs-resume.md).

**Validation:** Both status files showed the runs as running, and each process's resolved `args.yaml` confirmed 300000 inference samples. The original stop checkpoints were kept at launch.

**Related experiment:** [E066](experiment_logbook.md#e066).

<a id="a019"></a>

## A019 — 2026-11-23 10:28:00 −06:00 — Compare 10k and 300k reward inference

Codex ran a controlled 10k-vs-300k reward comparison on the stopped checkpoints. The full model improved on all three tasks; the current model gained on juggle, lost on touch and was unchanged on reach.

**Scope:** A controlled reward comparison between the two inference sample sizes.

**Work and decisions:** Both conditions used the stopped checkpoints and the same 10 evaluation seeds. The 10k inference used a prefix of the previously saved 300k dataset.

**Deliverables:** [Writeup](../notes/scratch/experiments/2026-11-23_16-28_fb-10k-vs-300k-rewards.md).

**Validation:** The evaluation script completed. Its metadata records the checkpoint, sampling seed, episode seeds and raw metrics. Training stayed stopped.

**Unresolved work:** The result rests on one inference draw and 10 episodes, which limits certainty.

**Related experiment:** [E065](experiment_logbook.md#e065).

<a id="a018"></a>

## A018 — 2026-11-23 10:24:00 −06:00 — Stop FB trainers and run 300k inference

Codex stopped both FB trainers with verified checkpoints and ran 300k-sample reward-z inference and evaluation for all three tasks on both models.

**Scope:** Stop the current jobs and perform 300k reward-z inference now.

**Work and decisions:** Codex sent SIGTERM to both trainers and confirmed complete checkpoint saves at 29,621,664 / 29,966,976 steps and that the processes exited. It then ran 300k inference for all three tasks on both models and saved the new datasets, latents and evaluations. **Correction:** Codex first proposed restarting the trainers. It corrected this before acting, to honor the explicit stop request, and no trainers were restarted.

**Deliverables:** [Results](../notes/scratch/experiments/2026-11-23_16-22_fb-300k-inference.md).

**Validation:** Each model had exactly 300k rows. The 50-dimensional latents were finite with norm √50, and the 10 evaluation episodes per task completed.

**Unresolved work:** The trainers were left stopped. Allocation 1159444 and the pending continuation 1162255 were not cancelled; the continuation configs use 300k.

**Related experiment:** [E064](experiment_logbook.md#e064).

<a id="a017"></a>

## A017 — 2026-11-23 10:20:00 −06:00 — Live FB training status

A read-only check found both FB trainers live at about 29.6M / 29.9M steps (about 350 steps/s each), and found that continuation job 1162255 had been submitted.

**Scope:** Check current training progress.

**Work and decisions:** Codex inspected the scheduler, processes and metrics without changing anything. Both original trainer PIDs were live on allocation 1159444 (`c610-072`) at 100 % GPU utilization. Fresh metrics showed full at 29.57M steps (346 steps/s) and current at 29.92M (351 steps/s), with the latest checkpoints at 29.50M / 29.75M. No non-finite scalar training metrics were found. The latest juggle evaluation return was 83.0 / 27.9 (full / current), and the current model was also weaker on touch and reach. These evaluations used 10 episodes and still ran with the 10k inference setting that was loaded at launch.

**Deliverables:** Status report only.

**Validation:** `scontrol` showed continuation job 1162255, submitted 2026-11-22 18:06 CST and pending on `afterany:1159444`. This supersedes the "not submitted" status in [A016](#a016).

**Unresolved work:** At the observed average throughput, about 16 hours remained, likely finishing before the allocation expired on Nov 24 at 06:11 CST. This was an estimate.

<a id="a016"></a>

## A016 — 2026-11-22 18:03:00 −06:00 — Prepare the 50M sbatch continuation

Codex generated a 50M sbatch continuation bundle but could not submit it, because the SSH probe to the Vista login node needed interactive authentication.

**Scope:** Set up sbatch training through 50M steps.

**Work and decisions:** Codex generated `runs/fb/slurm/50m_after_1159444/` with the repository's handoff generator. Both runs resume their latest checkpoints with 300k inference, on one GH node for 48 h, with the dependency `afterany:1159444`.

**Deliverables:** `runs/fb/slurm/50m_after_1159444/` (gitignored), documented in [`fb-50m.md`](../notes/docs/training/fb-50m.md).

**Validation:** Both shell scripts passed `bash -n`. The parsed YAMLs had the correct targets, inference counts, resume paths and safety margins. Both latest checkpoints were complete at 9.25M, and the dependency was verified.

**Unresolved work:** The bundle was left not submitted, with no job ID. Running trainers and scheduler jobs were not modified. The handoff was for the user to run `submit.sh` from an authenticated login-node shell. (Superseded by [A017](#a017): it was submitted as job 1162255.)

<a id="a015"></a>

## A015 — 2026-11-22 17:57:00 −06:00 — Adopt 300k reward-z samples

Codex made 300k samples the default for reward-z inference in the shared FB arguments, the canonical configs and the prepared continuations.

**Scope:** Document the convergence study and use 300k samples in future.

**Work and decisions:** Codex set 300000 in the shared FB Args default, the four canonical configs and both prepared 50M continuation YAMLs. It documented the decision, the evidence, the replay-size cap, and how existing processes and saved datasets behave. The prior experiment writeup was left unchanged as the record.

**Deliverables:** [`fb-50m.md` § Reward-inference sample size](../notes/docs/training/fb-50m.md), `configs/fb/*.yaml`.

**Validation:** The configurations were parsed, and the default and the diff were checked for whitespace.

**Unresolved work:** The running trainers were not restarted, so they kept their loaded 10k setting. Other historical prepared bundles must be regenerated, or their explicit overrides updated, before use.

**Related experiment:** [E063](experiment_logbook.md#e063).

<a id="a014"></a>

## A014 — 2026-11-22 17:41:00 −06:00 — FB latent inference convergence

Codex measured how stable the reward-inferred z is across replay sample sizes: 100k samples gave under 5° p95 error and 300k under 2°. No inference settings were changed in this task.

**Scope:** Compare reward-inferred z stability across state dataset sizes.

**Work and decisions:** Codex froze the matched 8.75M full and current policies with their 1M replay buffers, added a CPU analysis script, and ran 30 repeats at nine dataset sizes for three tasks.

**Deliverables:** [Writeup](../notes/scratch/experiments/2026-11-22_23-41_fb-z-convergence.md), `scripts/fb/analyze_z_convergence.py`.

**Validation:** On 1k states, the cached computation matched real reward inference. The full analysis completed, the plot was inspected and whitespace was checked. Live training continued.

**Unresolved work:** Whether policy return is sensitive to the sample size, and whether later checkpoints converge the same way.

**Related experiment:** [E063](experiment_logbook.md#e063).

<a id="a013"></a>

## A013 — 2026-11-22 16:59:00 −06:00 — Resume FB trainers on allocation 1159444

Codex relaunched both FB 50M trainers on the existing allocation 1159444 from their latest checkpoints, with full replay restored.

**Scope:** Launch the 50M jobs on existing allocation `1159444`.

**Work and decisions:** Codex checked the configs, checkpoints, node, allocation deadline, and that no trainers were already running. It then launched the full and current trainers detached, resuming from the latest checkpoints, and updated the run process metadata and the experiment index.

**Deliverables:** [Resume writeup](../notes/scratch/experiments/2026-11-22_22-57_fb-50m-resume-1159444.md).

**Validation:** Both runs restored 1M replay entries without a refill and advanced past their saved counters to 7.96M / 8.02M with finite metrics, at 100 % GPU.

**Unresolved work:** Training stayed in flight. A checkpoint stop was configured for 2026-11-24 06:06 CST, five minutes before the allocation expired.

**Related experiment:** [E062](experiment_logbook.md#e062).

<a id="a012"></a>

## A012 — 2026-11-22 16:54:00 −06:00 — FB status check and first logbook setup

Codex found that allocation 1159444 held no running FB trainers, and created the first agent logbook (`notes/docs/agent-logbook.md`, since replaced by this file).

**Scope:** Inspect FB training, specifically allocation `1159444`, and make sure documentation, an experiment logbook and an agent logbook exist.

**Work and decisions:** Codex read Slurm accounting and the FB status, checkpoint and metrics files, and inspected live processes and the GPU on `c610-072`. It found the existing `docs/`, the detailed `notes/docs/`, and the dated experiment writeups with their index, and created the agent logbook. **Correction:** The first response checked only scheduler state and artifacts, without looking at processes inside `1159444`. The follow-up checked the node directly and confirmed that nothing was training there.

**Deliverables:** `notes/docs/agent-logbook.md` (migrated into this file on 2026-11-27).

**Validation:** At 16:52 CST, allocation `1159444` was running but had no Python or FB trainers: 0 % GPU utilization, 0 MiB used, no GPU processes. Its batch process was `sleep 172800`, and the allocation ended 2026-11-24 06:11 CST. The process records for `runs/fb/realplant_full_50M` and `runs/fb/realplant_current_50M` pointed to the old allocation `1154576` on `c620-022`. Both reported `paused_for_allocation`, at 7,944,864 and 8,000,000 steps, and their logs last changed around 06:46 CST. Prototype job `1159911` had completed at 16:29 CST; all four seeds reached 1M steps and exited with code 0. Documentation links and whitespace were checked, and no code changed.

**Unresolved work:** Codex found no evidence in the inspected scheduler history or logs that the prepared `runs/fb/slurm/50m_continuation/submit.sh` had been submitted. Resuming training was still outstanding. No jobs were started, stopped or modified.

<a id="a011"></a>

## A011 — 2026-11-22 16:22:00 −06:00 — FB puck-goal grid, 50M fast trainer and Slurm tooling (reconstructed)

Reconstructed from commit `ba15559` ("adding fb"). It added a puck-goal grid evaluation of the frozen FB policies, the CUDA-graph 50M FB trainer with its continuation configs, and a Vista Slurm bundle generator.

**Scope:** Inferred from the commit and its writeups; the original request was not recorded.

**Work and decisions:** Added `scripts/fb/evaluate_puck_grid.py`, the fast trainer (`fast_training.py`, `fast_update.py`, `fast_checkpoint.py`), `prepare_50m_continuation.py`, `slurm_jobs.py`, their tests, `configs/fb/fb_50M_{full,current}.yaml`, and the docs [`fb-50m.md`](../notes/docs/training/fb-50m.md), [`fb-puck-grid.md`](../notes/docs/training/fb-puck-grid.md) and [`fb-slurm.md`](../notes/docs/training/fb-slurm.md).

**Deliverables:** Commit `ba15559`.

**Validation:** The commit adds `test_fast_training.py`, `test_puck_grid.py` and `test_slurm_jobs.py`. The commit does not record whether they were run.

**Related experiments:** [E060](experiment_logbook.md#e060), [E061](experiment_logbook.md#e061).

<a id="a010"></a>

## A010 — 2026-11-21 20:33:00 −06:00 — Current-observation backward FB model (reconstructed)

Reconstructed from commits `bbbdac9` and `acb67de`. They added a backward model that sees only current observations and recorded the launch of its one-million-step comparison run.

**Scope:** Inferred from the commits; the original request was not recorded.

**Work and decisions:** A six-input backward network B with the forward model and actor unchanged, plus a config and a launch record for a seed-0 comparison.

**Deliverables:** Commits `bbbdac9`, `acb67de`, [`fb-online.md`](../notes/docs/training/fb-online.md).

**Validation:** The writeup reports nine passing tests and a CUDA/CPU checkpoint smoke test.

**Related experiment:** [E059](experiment_logbook.md#e059).

<a id="a009"></a>

## A009 — 2026-11-21 16:28:00 −06:00 — Online FB training on the real-plant sim (reconstructed)

Reconstructed from commits `77ee92e` and `091c878`. They added online forward-backward training with task inference, W&B metrics and evaluation GIFs, and recorded the launch of a one-million-step run.

**Scope:** Inferred from the commits; the original request was not recorded.

**Work and decisions:** Online FB trainer under `scripts/fb/`, configs under `configs/fb/`, and the doc [`fb-online.md`](../notes/docs/training/fb-online.md).

**Deliverables:** Commits `77ee92e`, `091c878`.

**Validation:** The smoke writeup reports six CPU/CUDA tests passing and a 1,000-step online run with checkpoint reload.

**Related experiments:** [E057](experiment_logbook.md#e057), [E058](experiment_logbook.md#e058).

<a id="a008"></a>

## A008 — 2026-11-08 15:09:00 −06:00 — New-sim from-scratch policies (reconstructed)

Reconstructed from commits `26f06df` and `099263a` (author rohanpatel01). They added from-scratch new-sim policies trained with a 7000-step cap plus SWA, and their reproduction scripts.

**Scope:** Inferred from the commits; the original request and agent identity were not recorded.

**Deliverables:** Commits `26f06df`, `099263a`.

**Validation:** Not recorded in the commits. The results are in the linked writeup.

**Related experiment:** [E056](experiment_logbook.md#e056).

<a id="a007"></a>

## A007 — 2026-10-31 02:12:00 −05:00 — Real-plant "new sim" and its policies (reconstructed)

Reconstructed from commit `e1bc2fc` (author rohanpatel01). It added the real-plant proxy sim config, the action-latency wrapper and the policies that juggle on it, plus three writeups.

**Scope:** Inferred from the commit; the original request and agent identity were not recorded.

**Deliverables:** Commit `e1bc2fc`. `configs/new_juggle/sysid_v2_hist4_realplant.yaml`, `scripts/rma/action_latency.py`.

**Validation:** Not recorded in the commit. The results are in the linked writeups.

**Related experiments:** [E051](experiment_logbook.md#e051), [E054](experiment_logbook.md#e054), [E055](experiment_logbook.md#e055).

<a id="a006"></a>

## A006 — 2026-10-30 14:37:00 −05:00 — Strike shaping and opt-in edge-velocity fix (reconstructed)

Reconstructed from commits `812dec1` and `c986c73` (author rohanpatel01). They added training-only strike shaping and an opt-in fix for the top-edge paddle velocity, and documented the toggle in `CLAUDE.md`.

**Scope:** Inferred from the commits; the original request and agent identity were not recorded.

**Deliverables:** Commits `812dec1`, `c986c73`. `scripts/rma/motion_shaping.py`, `scripts/rma/edge_velocity_fix.py`.

**Validation:** Not recorded in the commits. The results are in the linked writeups.

**Related experiments:** [E050](experiment_logbook.md#e050), [E052](experiment_logbook.md#e052), [E053](experiment_logbook.md#e053).

<a id="a005"></a>

## A005 — 2026-10-29 16:44:00 −05:00 — Juggling ceiling final recipe (reconstructed)

Reconstructed from commit `fe61fcb` (author rohanpatel01). It added the final juggling-ceiling recipe and its 5 selected policies.

**Scope:** Inferred from the commit; the original request and agent identity were not recorded.

**Deliverables:** Commit `fe61fcb`.

**Validation:** Not recorded in the commit. The results are in the linked writeup.

**Related experiment:** [E049](experiment_logbook.md#e049).

<a id="a004"></a>

## A004 — 2026-10-21 20:15:00 −05:00 — Original-sensing sustained juggling (reconstructed)

Reconstructed from commits `9ad6bee`, `d06ff09` and `84620a0`. They kept the canonical sensing in sustained-juggling training, recorded the original-sensing results and a matched baseline, and documented a fine-tuning regression.

**Scope:** Inferred from the commits and [`docs/juggling-original-sensing.md`](juggling-original-sensing.md), which states the user's requirement to keep the original sensing during training.

**Deliverables:** Commits `9ad6bee`, `d06ff09`, `84620a0`.

**Validation:** Not recorded in the commits. The results are in the linked writeup.

**Related experiment:** [E048](experiment_logbook.md#e048).

<a id="a003"></a>

## A003 — 2026-10-21 15:50:00 −05:00 — Sustained and clean juggling experiments (reconstructed)

Reconstructed from commits `4a64790`, `af4eeec`, `56eaa6a`, `2cb342b`, `6e099bc` and `76d1d2c`. They fixed continuing-task training, added sustained-juggling and clean-sim experiments with adaptive iterations, and recorded two clean iterations with compact GIFs.

**Scope:** Inferred from the commits; the original request was not recorded.

**Deliverables:** Commits above. [`notes/docs/training/sustained-juggling.md`](../notes/docs/training/sustained-juggling.md), [`docs/juggling-iterations.md`](juggling-iterations.md), [`docs/assets/juggling/`](assets/juggling/README.md).

**Validation:** Not recorded in the commits. The results are in the linked writeups.

**Related experiments:** [E043](experiment_logbook.md#e043), [E044](experiment_logbook.md#e044), [E045](experiment_logbook.md#e045), [E046](experiment_logbook.md#e046), [E047](experiment_logbook.md#e047).

<a id="a002"></a>

## A002 — 2026-10-19 16:48:00 −05:00 — Sim2real gap diagnosis: camera lag and fine-tuning (reconstructed)

Reconstructed from commit `97c1ef4` (author rohanpatel01). It recorded eight sim2sim and real-data analyses of the hist4 juggling sim-to-real drop, which identified puck camera lag as the largest factor.

**Scope:** Inferred from the commit; the original request and agent identity were not recorded.

**Deliverables:** Commit `97c1ef4`. New sim options `puck_obs_lag_seconds` and `puck_obs_lag_frame_period`.

**Validation:** Not recorded in the commit. The results are in the linked writeups.

**Related experiments:** [E035](experiment_logbook.md#e035) to [E042](experiment_logbook.md#e042).

<a id="a001"></a>

## A001 — 2026-10-15 21:19:00 −05:00 — Real-rollout gap sources and occlusion map (reconstructed)

Reconstructed from commit `5698cfb` (author rohanpatel01). It analyzed the 2026-10-14 real rollouts for sim-vs-real gap sources and added a real occlusion map to the sim.

**Scope:** Inferred from the commit; the original request and agent identity were not recorded.

**Deliverables:** Commit `5698cfb`. New sim option `occlusion_map_path`.

**Validation:** Not recorded in the commit. The results are in the linked writeups.

**Related experiments:** [E033](experiment_logbook.md#e033), [E034](experiment_logbook.md#e034).
