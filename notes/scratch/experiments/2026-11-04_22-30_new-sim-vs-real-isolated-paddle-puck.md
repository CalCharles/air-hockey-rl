# Does the new sim reproduce the real paddle and the real puck? Each tested in isolation

- **Date**: 2026-11-04 22:30 UTC
- **Status**: done
- **Run dirs**: `runs/analysis/sim_vs_real/` (`summary.json`, `paddle_raw.json`, `puck_raw.json`, `gifs/`)
- **Code**: `scripts/analysis/sim_vs_real_isolated.py`
- **Sim**: `configs/new_juggle/sysid_v2_hist4_realplant.yaml` + 2-step action latency (noise and terminations off)
- **Related**: [`2026-10-30_17-40`](2026-10-30_17-40_ceiling-sim2real-paddle-plant-gap.md) (earlier whole-episode paddle replay), [`2026-11-04_20-28`](2026-11-04_20-28_real-robot-mlp-world-model.md) (MLP world model)

## Question
Over the window that matters for searching better actions after a hit (67 steps = the mean time from the last successful
hit to episode end on the real data), how far does the new sim's paddle drift from the real paddle under the same
actions, and how far does the sim puck drift from the real puck from the same start state? Paddle and puck are tested
separately, with no interaction between them.

## Setup
All 121 real episodes (`scripts/world_model/data.py` loaders: observation frame, reset-tail start state, estop
duplicates dropped).

**Paddle**: the sim puck is a sensor.
- **Whole episode:** start at the real paddle state before the first action, then replay every logged action open loop.
- **Horizon test:** every 10 steps, sync for 10 steps (logged actions applied, position and velocity overwritten with the
  real ones after each step, so the command filter, PID integral and latency queue carry the real history), then run
  67 steps open loop.
- **Last-hit windows:** the same, starting right after each episode's last successful hit (juggle-counter definition)
  and running to the episode end.

**Puck**: the sim paddle is a sensor.
- Episodes are cut at real paddle–puck contacts (centre distance < 10.3 cm).
- In each contact-free segment the sim puck starts at the real state: position and velocity from a fit to the first 4
  real frames with the sim's gravity (fit rms < 1 cm).
- It is compared with the real puck at the real timestamps; occluded and ghost frames are skipped.
- 461 segments, mean length 52 steps; 406 include a side-wall bounce, 22 reach the robot end, none reach the far-end
  wall, 49 are free flight only.

## Results
Paddle position error (cm; mean ± std err over windows):

| Steps (s) | 1 | 5 | 10 | 25 | 50 | 67 (3.35 s) |
|---|---|---|---|---|---|---|
| Horizon test, all (5,444 windows) | 0.6 ± 0.0 | 1.8 ± 0.0 | 2.8 ± 0.0 | 5.0 ± 0.0 | 8.4 ± 0.1 | 10.2 ± 0.1 |
| Horizon test, wsshift only (2,026) | 0.6 | 2.1 | 3.2 | 5.8 | 9.7 | 11.9 |
| World model (MLP ensemble), wsshift holdout (2,034) | 0.3 | 1.2 | 1.8 | 2.8 | 4.6 | 5.9 |

- At 67 steps, 59 % of sim windows are still within 10.3 cm (the contact distance); 50 % stay within it for the whole
  window. The world model has 85 % within 10.3 cm at 67 steps.
- **Last-hit → end windows** (97, mean length 67.4): mean error 5.2 ± 0.4 cm, final 7.1 ± 0.7 cm, max 10.5 ± 0.7 cm;
  61 % stay within 10.3 cm throughout.
  - By dataset: sysid_v2 hist4 92 % (max 6.1 cm), eval_T10000 35 %, wsshift 25 % (max 18.0 ± 2.3 cm).
- **Whole episode open loop** (mean 520 steps): RMSE 11.6 ± 0.5 cm, of which x 2.5 cm and y 11.3 cm.
  - The error is almost all in y, the same y drift seen in the 2026-10-30 replay.
  - wsshift episodes are worst (15.7 cm). Their real workspace was shifted, but the sim's workspace limits are the
    original ones.

Puck position error (cm) by steps since segment start (n shrinks with k because segments end at the next contact):

| Steps | 1 | 5 | 10 | 25 | 50 | 67 |
|---|---|---|---|---|---|---|
| All segments | 1.2 ± 0.0 | 1.5 ± 0.1 | 4.4 ± 0.1 | 12.6 ± 0.4 (n=419) | 29.7 ± 1.1 (n=283) | 38.5 ± 3.2 (n=55) |
| Free flight only (49) | 1.0 | 1.1 | 3.2 | 9.6 | 27.5 | (n=5) |
| Side-wall bounce (406) | 1.2 | 1.6 | 4.5 | 12.9 | 29.9 | 37.0 |
| wsshift only | 1.2 | 1.8 | 4.5 | 12.0 | 30.5 | 40.4 |

- The puck leaves the 10.3 cm band after 25.2 ± 0.5 steps; only 8 % of segments stay within it throughout.
- **Free flight diverges about as fast as segments with a wall bounce**, so the side-wall model is not the main error
  source.
- **Much of the error is the start-state estimate, not the physics.** Fitting the start over 8 frames instead of 4 cuts
  the error at 25 steps from 12.6 to 7.9 cm (12 frames: 7.2 cm). The longer fits keep fewer segments (276 / 211 pass the
  fit check), so this is indicative, not a like-for-like comparison.
- **Systematic part:**
  - The signed error is small at 10–25 steps; by 50 steps the sim puck is 5.0 ± 1.8 cm further from the robot than the
    real one.
  - A constant-acceleration fit to real free-flight segments gives 0.87 ± 0.04 m/s² toward the robot end, vs 0.73 in the
    sim. So the sim's effective gravity may be ~20 % too weak on this data; that fit also absorbs damping, so treat it as
    a lead, not a measurement.

GIFs (real solid, sim ghost; camera image above the top-down view), in `runs/analysis/sim_vs_real/gifs/`:
- `paddle_{good,typical,bad}_lasthit_window.gif`: last-hit windows at the 10th / 50th / 90th percentile of error
  (2.0 / 3.7 / 10.4 cm mean).
- `puck_{good,typical,bad}_segment.gif`: segments of ≥ 30 steps at the 10th / 50th / 90th percentile
  (5.8 / 13.2 / 27.8 cm mean).

## Conclusion
- **Paddle:** the new sim is usable for about the first 1–1.5 s after a hit (≤ 5 cm at 25 steps) and marginal at the full
  67-step window. The world model tracks the real paddle about 2× better at every horizon. The error is in y, and it is
  largest on the shifted-workspace runs.
- **Puck:** even in free flight the sim drifts past the 10 cm contact distance after ~25 steps (1.25 s). Part of that is
  the noisy 4-frame start estimate, and part looks like a gravity mismatch (sim puck returns too slowly).
- **Overall:** for 67-step rollouts from a real state, neither part is accurate enough for a reliable hit vs miss
  verdict.

## Next
- Refit the puck's gravity / damping on these policy episodes (the v2 values came from the mouse dataset), then repeat
  the puck test.
- Refit the paddle's y response (the y gain / drift) and add the wsshift workspace limits to the sim.
- Rerun the puck test with a better start state (longer or smoothed fit, or start mid-flight) on the same segments, to
  get the physics-only error.
