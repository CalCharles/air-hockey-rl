# Reproducing the sustained juggling oracle in S2

**Use the scratch cap-7,000 recipe with the history actor and average its last 40% of checkpoints.** A specialist learns the downstream juggling reward directly in each fixed target simulator. Use the original real-plant simulator as a separate positive control called `proxy`. This is a simulation benchmark for transfer. It uses millions of simulated transitions, zero robot transitions and no CRL initialization. Keep the under-40k target-data budget for the adaptation methods.

The [December replication](../notes/scratch/experiments/2026-12-29_05-11_s2-sustained-oracle.md) includes survival curves, per-seed results and artifact paths. On S2_2 the raw stop reached 500 seconds on 19/300 launches. The averaged actor reached 278/300. Keep both checkpoints for diagnosis.

## Which recipe was transferred

The [November 3 experiment](../notes/scratch/experiments/2026-11-03_08-19_new-sim-from-scratch-convergence-cap7000.md) and the [archived model card](../latest_models/ceiling/newsim_scratch_cap7000_swa/README.md) identify `term03_nopretanh` on the new simulator. The historical five **proxy** actors reached 10,000 steps in 96%, 88%, 94%, 96% and 96% of their 100 launches. The mean was 94%. Treat that as a reference for the proxy only.

* Start with [cap7000_s0.yaml](../configs/ceiling/generated/scratch_newsim/cap7000_s0.yaml) or its matching seed and [cap7000_sim.yaml](../configs/ceiling/generated/scratch_newsim/cap7000_sim.yaml). The archived `seedN/args_actor_training.yaml` describes actor training. The neighboring `args.yaml` describes a **later frozen-actor critic fit**. Mixing these up disables actor learning.
* [The runner](../scripts/ceiling/s2_sustained.py) checks the generated settings against the archived files, launches [the original TD3 trainer](../scripts/rma/train_base_policy.py), then checks its resolved settings, including defaults. It changes paths, seed-specific run names and the stop-file path. A target also gets exactly its ten simulator parameter overrides from [settings.s2.targets](../configs/crl/sim2sim/targets.json). Domain randomization stays off. Keep paddle damping at each target's specified value and the action scale at 1. The proxy retains damping 17.
* Box2D runs at 20 Hz with noisy four-frame observations, random puck occlusions, interpolated 25 ms puck lag, and a separate two-step command queue. The first two actions applied after reset are zero. The actor remembers the commands it issued. Do not add a second delay in the simulator.

| Component | Historical setting |
|---|---|
| Policy | `history_privileged`, 30 observation values and previous action, plus a learned encoding of 50 steps of 8 latest-frame and action features. The actor only needs observable inputs. |
| Critics | Twin TD3 critics with eight additional puck and paddle position and velocity features from `env.current_state` during training. The evaluator measures impacts directly in Box2D. |
| Training reward | `puck_juggle_upper_half_reward` with [training-only motion shaping](../scripts/rma/motion_shaping.py). Penalize proximity to the top 5 cm of the workspace (up to 0.5 per step), terminate contact within 3 cm, subtract 3 on contacts below 0.3 m/s forward paddle speed and add up to 2 for outgoing puck speed between 1.5 and 3.5 m/s. No pre-tanh penalty. |
| Replay and exploration | Single prioritized buffer. Critic batches mix 70% prioritized and 30% uniform samples. Warm up for 20k steps. Five-step exploration primitives anneal from probability 0.15 to 0.05 over 200k steps. |
| Optimization | Discount 0.995, batch 512, actor LR 0.0003, critic LR 0.001. Every 32 transitions run 8 critic and 2 actor updates. Update targets every 10 critic updates with τ = 0.005. |
| Horizons | Train with a 7,000-step cap. Test separately at 250 and 10,000 steps. The earlier short-budget TD3 baseline used a 250-step training cap, a memoryless head over hist4, discount 0.975 and a fixed 2M budget. |

## Run one specialist

From the repository root, use the project virtual environment and a fresh, writable output root. The trainer needs CUDA. Evaluation runs on CPU. These commands use a single example target and training seed.

```bash
source .venv/bin/activate
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
root=/datashelf1/mrudolph/s2_sustained_example/runs
target=s2_0
seed=0
job=(--root "$root" --target "$target" --seed "$seed")
python -m scripts.ceiling.s2_sustained prepare "${job[@]}"
CUDA_VISIBLE_DEVICES=0 python -m scripts.ceiling.s2_sustained train "${job[@]}"
CUDA_VISIBLE_DEVICES="" python -m scripts.ceiling.s2_sustained_eval "${job[@]}" --workers 6
```

Repeat for `proxy`, `s2_0`, `s2_1`, `s2_2`, `s2_3` and `s2_4`, with training seeds 0, 1 and 2. That gives 15 independent S2 specialists and three proxy controls. Seeds 3 and 4 are available for an expanded replication. Keep every seed in the result, including failures to learn. The original broader sweep also compared a different cap and allowed replacement seeds.

On sp1–sp3 choose a distinct node-local root such as `/var/local/mrudolph/<campaign>/runs`. The SP nodes cannot mount the datashelf. Launch in a persistent worker, pin a free GPU, keep `assets/` with any isolated source copy, and pull finished outputs to persistent storage from the cluster. A source export without `.git` needs `ORACLE_COMMIT` set to its original commit. Save the scripts with the export as well.

## Checkpoint selection

The runner reuses [the historical convergence function](../scripts/ceiling/scratch_newsim_orchestrator.py). It saves a checkpoint every 100k steps, checks at 5M, 7M, 9M, 11M and 13M and gives the trainer a 15M ceiling. Each check compares the two halves of the preceding million steps. The relative change in mean Q loss, actor loss **and** training episode return must each be below 10%, and the later mean return must exceed 50. A run still at or below 50 from 9M onward stops with `low_return`. At the budget, the last numbered checkpoint is 14.9M. Keep the stopping reason in the report.

For selected step M, [SWA](../scripts/ceiling/swa.py) averages the actor's `model.pth` at every 100k from 0.6 × M through M inclusive, rounding the lower endpoint to the nearest 100k. A 5M stop averages 21 actors from 3M through 5M. The selected raw checkpoint is the exact numbered checkpoint at the gate. The process can take extra steps while stopping. Neither test success nor the checkpoint preview determines M.

Each `<target>_s<seed>/` contains `run.yaml`, `sim.yaml`, `train.log`, `status.json`, `train/checkpoint_*/`, `selection.json`, `swa/sources.txt` and `swa/model.pth`. For a cleanly trained run with interrupted averaging, repeat `python -m scripts.ceiling.s2_sustained finish "${job[@]}"`. Interrupted evaluations can be rerun with the same command. A failed trainer has no replay snapshot. Preserve its files and restart from scratch in a fresh directory.

## Measure real rallies

Use [the delayed evaluator](../scripts/ceiling/s2_sustained_eval.py) for the averaged actor (`swa`), the exact raw stop (`raw`) and the raw 2M checkpoint (`raw_2m`). The trainer's asynchronous survival preview omits the external action queue. It is unsuitable for reporting transfer performance. All reported episodes use a fresh simulator, reset history, two queued zero commands and the unshaped task reward.

| Purpose | Launch seeds per policy | Control steps | Duration at 20 Hz |
|---|---|---:|---:|
| Optional progress check | 10,000–10,031 | 250 | 12.5 s |
| Matched short comparison | 9,000,000–9,000,999 | 250 | 12.5 s |
| Historical sustained test | 1,000,000–1,000,099 | 10,000 | 500 s |

A **hit** is an incoming impact recorded by Box2D. One bounce can register several contact frames. A **return** requires a new hit followed by the puck crossing center toward the opponent. A **timeout** means the puck remained in play through the cap. A loss on the final step counts as a loss. The evaluator sets the simulator limit one step later to distinguish these cases. Historical `reach_10000` includes a loss on the final step. Add `loss_on_last` to `timeouts` to recover that convention.

Inspect `evaluation/results.json` for model checksums and aggregate counts, `evaluation/<tag>/episodes_<cap>.csv` for individual outcomes, and `evaluation/<tag>/<sha256>/clip_{0,1,2}.npz` for the first three short trajectories. Compare all three training seeds per environment. Report timeout rates, physical hits and returns alongside reward. Launches repeat across policies and targets.

For an early preview after the corresponding checkpoint is fully written, run

```bash
CUDA_VISIBLE_DEVICES="" python -m scripts.ceiling.s2_sustained_eval "${job[@]}" --validation-step 1000000 --workers 4
```

Merge per-seed directories under the same `runs/` root. The [report script](../scripts/ceiling/s2_sustained_report.py) writes `README.md`, `progress.csv`, `metrics.csv` and, if available, `validation.csv` **one level above** that root. Use a dedicated campaign directory. Omit `--plot` during training. The final plot compares survival on the same long-test launches at every elapsed second.

```bash
python -m scripts.ceiling.s2_sustained_report --root "$root" --plot
```

## Where the real-world experiment begins

The averaged actor is sufficient for inference. A later [historical critic fit](../latest_models/ceiling/newsim_scratch_cap7000_swa/README.md) put the averaged actor into both actor slots, froze it and warm-started the twin critics and targets from the final raw checkpoint. It fitted them for 2M additional simulator steps on that actor's data with primitive probability 0.05. The helper scripts under `scripts/ceiling/swa_critic_fit/` contain the original run names and stop steps. Remap them to the intended simulator and selected checkpoints before using them for a new experiment. An oracle SWA directory alone is an actor bundle. It contains no refitted critics or robot validation.
