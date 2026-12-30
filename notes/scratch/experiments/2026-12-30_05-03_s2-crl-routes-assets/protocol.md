# Reproducing the CRL transfer runs

The original [experiment](../2026-12-30_05-03_s2-crl-routes.md) used the checkout at `ae890de` plus the accompanying S2 routes files. The archive at `/datashelf1/mrudolph/s2_routes_20261230` contains the extracted actor, launch commands, checkpoints, episode logs, per-episode CSVs, video, deployable-format examples and verification records. The three direct-SSH hosts were sp1, sp2 and sp3 (slurm-p001 through slurm-p003). Neural TD3 used Quadro RTX 6000 GPUs 0–3 on each host. The other searches and evaluations ran on CPU. The training scripts run from the repository root with its PyTorch environment. Use one CPU thread for each single-policy worker.

## A 40k trial

Use a fresh working directory on a compute host. On the original hosts, stage `base.pt` from the archive into the local run root first. Re-extraction is optional. With Python msgpack available, run `python -m scripts.goal_conditioned_rl.s2_routes --root "$work" --extract /path/to/final_policy.msgpack` instead of staging the base. The source file was `/datashelf1/mrudolph/s2td3_28/final_policy.msgpack`, SHA-256 `c373a1229ad527b47a1c4f905051bb779a69dca33fb8fb4d498a3d7937b561f7`. This loads only head 0's deterministic actor.

The following examples use separate 40k budgets. There is no handoff of data between methods.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=/var/local/$USER/s2_routes_reproduction
target=proxy
seed=0
pkg=scripts.goal_conditioned_rl

# The hybrid that learns the observation forecast and policy coefficients.
.venv/bin/python -m "$pkg.s2_route_search" --root "$work" --target "$target" \
  --group forecast --forecast --method hybrid --seed "$seed" --steps 40000

# The hybrid that chooses the closest frozen action to a steering proposal.
.venv/bin/python -m "$pkg.s2_project" --root "$work" --target "$target" \
  --group calibrate --calibrate --method hybrid --seed "$seed" --steps 40000

# For both runs, substitute goal or residual to reproduce the other routes.
# The corresponding no-CRL controls use these commands.
.venv/bin/python -m "$pkg.s2_route_search" --root "$work" --target "$target" \
  --group affine --method direct --seed "$seed" --steps 40000
.venv/bin/python -m "$pkg.s2_project" --root "$work" --target "$target" \
  --group calibrate --calibrate --method tracker --seed "$seed" --steps 40000
```

## Inputs and update rules

The Box2D targets use five recent observations of each object's position and validity, a 25 ms puck lag, noisy and occasionally occluded puck measurements, hist4 paddle control, and two queued commands at 20 Hz. The actor never gets the target's simulation parameters or the true puck pose. Scoring code alone reads contacts and true crossings for diagnostics. The policy sees the ordinary 30 floats, its previous issued command, and where needed a 50-step window of observed frames and issued commands. Each reset clears the command history. See [the state builder](../../../../scripts/goal_conditioned_rl/crl_env.py).

- **Forecast and search.** Collect 5,000 steps with fixed center CRL and 0.1 Gaussian exploration, including those steps in the budget. Fit a ridge regression of the next two-step change in observed positions on all 30 current observation values, six previous commands, and a constant. Exclude examples across resets. Keep the validity flags and clip position corrections to ±0.5 m. Send the predicted observation to CRL and to the adapter. A six-coefficient affine map followed by tanh uses longitudinal puck position and velocity, paddle position, lateral displacement and lateral puck velocity. A goal head shifts the center inside the upper-half box with zero goal velocity. A residual head can add up to 0.65 longitudinally and 0.20 laterally. The hybrid uses both heads. Four rounds search ten coefficient vectors at a time, fitting the top three. A final comparison includes the zero adapter, search mean and last three elites. All rounds together cost 35,000 steps. The six-coefficient direct control searches full commands for 40,000 steps without CRL or a forecast. It has a different action space and search dimension. The direct control does not use the task-specific steering proposal.
- **Steering and search.** Estimate velocity from four observed intervals. Use a smooth retract/strike rule based on predicted longitudinal puck position. Aim laterally at the puck extrapolated by 0.25 s, with side-rail reflection and paddle-speed damping. Use the two timing and power combinations in [calibration](../../../../scripts/goal_conditioned_rl/s2_project.py), each with three lateral gains and two damping values. For a given state, score all 35 original goal actions in one forward pass by squared distance to the proposed command. The goal route sends the nearest action, the residual route starts from center alone, and the hybrid combines nearest-goal selection with a correction. Each correction component is clipped at ±0.15. All final commands stay in [−1, 1]. The direct control sends the steering proposal. All four arms search over the same 12 settings. Randomize the order of active candidates on each pass and give every trial a fresh launch. Prune to six, three and two survivors after complete passes crossing 32%, 60% and 80% of the budget, respectively. At 40k, choose the survivor with the highest cumulative mean raw return. Charge the final partial episode and exclude it from ranking if censored.
- **Neural TD3.** A zero-initialized head on a small history network predicts continuous goals, bounded corrections of ±0.15, or both. Backpropagate through the frozen actor's goal input. Train fresh twin critics with both pending commands. The first 5k steps collect center CRL actions with 0.1 Gaussian noise, followed by 5k critic-only updates. Scratch uses uniform actions for collection. Online training uses one critic update per transition, actor delay four, batch 256, discount 0.975, actor learning rate 0.0001 and critic learning rate 0.001. Full actor fine-tuning uses 0.00001. The collector control starts a fresh actor with CRL data. This recipe differs from the earlier 34k TD3 study.

For the original S2 targets, neural trials first stopped at 34k. Continuations reused the same optimizer, targets and full reconstructed replay, reset at that boundary and restarted the CUDA random stream. The calibrated simulator ran a continuous 40k. To reproduce one continuation on a GPU, run the following.

```bash
.venv/bin/python -m "$pkg.s2_routes" --root "$work" --target s2_0 \
  --group primary --method hybrid --seed 0 --steps 34000
.venv/bin/python -m "$pkg.s2_routes" --root "$work" --target s2_0 \
  --group neural --extend primary --method hybrid --seed 0 --steps 40000
```

The 34k prefixes are already included in the final 40k counts. Earlier launcher commands relied on the original default of 34k. Use the explicit value above. The extra groups in the tables record exploratory trials. `affine` omits prediction, `lead` searches predictive horizon and gain, `strike` uses CRL for lateral steering, `leadstrike` also predicts the observation, `strike_track` uses direct steering, and `project` varies the timing but holds lateral steering gains fixed. The forecast-only result is the saved 5k checkpoint before tuning.

## Scoring and replay

Run the evaluator on the final checkpoint with no optimizer or learning. Validation used launches 12,000,000–12,000,095. The main six simulators used launches 13,000,000–13,000,511. Five newly drawn simulators used 14,000,000–14,000,255. The long diagnostic used 15,000,000–15,000,127 and a cap of 1,000. Each launch recreates the simulator with a matched seed. Single-row inference is intentional. Changing the batch size can change rounding and the subsequent physics.

```bash
run="$work/runs/calibrate/${target}_hybrid_${seed}"
.venv/bin/python -m "$pkg.s2_routes_eval" --target "$target" --checkpoint "$run/final.pt" \
  --first 13000000 --count 512 --cap 250 --batch-size 1 --workers 4 --out "$run/test.csv"
.venv/bin/python -m "$pkg.s2_routes_export" --checkpoint "$run/final.pt" --out "$work/hybrid.ts"
```

The [analysis script](../../../../scripts/goal_conditioned_rl/s2_routes_report.py) rebuilds all tables from the complete archive. Use `--root /datashelf1/mrudolph/s2_routes_20261230 --out /path/to/analysis`. It verifies the candidate decisions from the recorded rewards and checks each selected controller against a separate replay of all 12 options. The uniform reference is the exact expectation over 12 fixed controllers with no reward selection, evaluated on the same first 128 launches. No results from those replays are fed back to the optimizer. The [replay script](../../../../scripts/goal_conditioned_rl/s2_routes_video.py) reproduces the four-panel comparison with `--root` set to the archive and `--out` set to an MP4 path.

## Standalone use in simulation

The archive includes `policies/proxy_hybrid_0.ts`, `policies/proxy_tracker_0.ts` and `policies/s2_0_hybrid_0.ts`. Seed zero was chosen for illustration before comparing test scores. The exported CPU models take flat float32 tensors and require only PyTorch for inference. The observation uses the same units, frame order, visibility flags and coordinate system as the simulator. The caller supplies the history and resets the previous command to zero each episode.

```python
from pathlib import Path
import torch

archive = Path("/datashelf1/mrudolph/s2_routes_20261230")
step = torch.jit.load(str(archive / "policies/proxy_hybrid_0.ts"), map_location="cpu").eval()
prev = torch.zeros(2)
with torch.inference_mode():
    obs = torch.as_tensor(observation, dtype=torch.float32).reshape(30)
    action = step(obs, prev)
    prev = action.clone()
```

For non-exported checkpoints use `s2_routes.load_policy(path).eval().get_action(x)` with `x` built by `StateBuilder(50, privileged=False)` and shaped `[1, 432]`. No hardware loader, motor command integration or physical evaluation was performed.
