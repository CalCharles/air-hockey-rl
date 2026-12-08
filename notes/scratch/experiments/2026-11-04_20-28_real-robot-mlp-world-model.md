# MLP world model of the real robot: 432-dim actor state + action → next paddle and puck position

- **Date**: 2026-11-04 20:28 UTC
- **Status**: done
- **Run dirs**: `runs/world_model/mlp_hist50/` (`cache.npz`, `dataset.json`, `models/fold{0..4}.pt|json`, `summary.json`, `horizon_eval.json`, `tb/fold{0..4}`, `gifs/`)
- **Code**: `scripts/world_model/data.py`, `scripts/world_model/train_mlp.py`, `scripts/world_model/rollout_gif.py`

## Question
How well can a plain ReLU MLP, trained with supervised MSE on real-robot transitions, predict the next paddle and puck
position from the same 432-dim state the best new-sim policy sees plus the action, on held-out real episodes, both one step
ahead and open loop over many steps?

## Setup
**Data** (episode HDF5s only; `estop/` files are byte-identical duplicates of other buckets and are dropped; `reset_hdf5/` has
no `policy_action`):

| Set | Source | Episodes | Transitions |
|---|---|---|---|
| Train / 5-fold CV | `td3_online_real_finetune`, `sysid_v2_real_workspace_original_hist4_ckpt1975000_newest_frame_maxr12_no_estop_count`, `eval_new_sim_T10000`, `evaluate_newsim_cap7000_recycle_seed0_trial3_ep5` | 105 | 41,483 |
| Holdout | `eval_new_sim_T10000_wsshift` | 16 | 21,390 |

**State (432)** = the actor's flat `policy_obs` of `latest_models/ceiling/newsim_scratch_cap7000_swa` (`rma_mode: history_privileged`):
paddle history t−4…t [x, y, occ] (15) | puck history (15) | 50-step window of [newest frame (6), action] for t−50…t−1 (400) |
last action (2). Input = state + a_t (434). Output = next paddle (x, y) and puck (x, y), predicted as a change from frame t.

Reconstruction from the logs:
- Each HDF5 row is written after `env.step`, so row k is the state reached by executing `policy_action[k]`. The state the
  policy acted from at k = 0 is the last row of the reset recording that ends 40–57 ms before the episode (paired by
  timestamp; 118 of 121 episodes pair, the other 3 start at row 0 and lose one transition).
- Frames are in the policy's observation frame: paddle = `pose[:, :2]` (= `paddle_actual` + (1.3359, −0.0376)), puck =
  `puck[:, :2]`, `puck[:, 2]` = occluded (1 = occluded; CLAUDE.md calls it `valid_flag` but the real env uses 1 = occluded).
- Episode-start padding as deployed: window = first frame repeated with zero actions (`StepHistoryBuffer.reset`), last
  action 0.
- **Check**: running the actor that produced each eval run (`night1__ft_term03_nopretanh_s1__swa1200k` for
  `eval_new_sim_T10000*/s1`) on the reconstructed states reproduces the logged action at **every** step from step 60 on
  (0 mismatches > 0.01 in 10,998 steps). The mismatches in the first ~58 steps come from the 8-step transition hold: the
  robot executes 0 there while the deployed `HistoryAgent` pushes the actor's *intended* action into its window. The world
  model uses the executed (logged) actions; the intended ones are not logged for most datasets.

**Target masking**: puck terms are masked when the puck is occluded at t+1, when the detection is the detector's fixed
false positive at (0.894, −0.293) (196 training targets, appears when the puck is lost at the far end), or when the puck
jumps > 0.5 m in one step (> 10 m/s). After masking, train and holdout have the same max visible puck step (0.42 m).
Inputs are left as logged.

**Model / training**: MLP 434 → 256 → 256 → 256 → 4, ReLU; inputs and target deltas z-scored with training-fold statistics;
Adam 1e-3, batch 512, ReduceLROnPlateau (×0.5, patience 30); early stopping on the fold's validation MSE (patience 100
epochs); best-validation weights kept. 5 folds by episode (21 episodes, ~8,300 transitions each); holdout logged but never
used for selection.

## Results
One-step MSE (m², positions; mean ± std err over 5 folds):

| | MSE (m²) | paddle x / y RMSE (cm) | puck x / y RMSE (cm) |
|---|---|---|---|
| Train (fold models) | 4.70e-5 ± 0.94e-5 | | |
| **CV validation** | **1.70e-4 ± 0.07e-4** | 0.38 / 0.23 | 1.98 / 1.67 |
| **Holdout (wsshift)** | **1.54e-4 ± 0.03e-4** | 0.39 / 0.23 | 1.86 / 1.62 |
| Holdout, 5-fold ensemble mean | 1.24e-4 | 0.33 / 0.19 | 1.66 / 1.47 |
| Copy-last-frame baseline | val 8.85e-4, holdout 9.30e-4 | | |

The best validation epoch was 17–68; validation loss then rose while training loss kept falling (training MSE reaches ~10×
below validation), so the model overfits quickly at this data size.

Open-loop rollouts on the holdout (ensemble; 2,062 start points every 10 steps, 50 steps each; mean ± std err of Euclidean
error):

| Horizon (steps / s) | 1 / 0.05 | 2 | 5 / 0.25 | 10 / 0.5 | 25 / 1.25 | 50 / 2.5 |
|---|---|---|---|---|---|---|
| Paddle (cm) | 0.30 ± 0.01 | 0.56 ± 0.01 | 1.23 ± 0.02 | 1.83 ± 0.03 | 2.83 ± 0.04 | 4.58 ± 0.07 |
| Puck (cm) | 1.71 ± 0.03 | 1.86 ± 0.05 | 4.21 ± 0.09 | 8.22 ± 0.18 | 23.3 ± 0.5 | 44.6 ± 0.7 |

GIFs (300 steps = 15 s, open loop from the episode start, real = solid, model = ghost):
`runs/world_model/mlp_hist50/gifs/holdout_ep0_start0_300steps.gif`, `holdout_ep8_start0_300steps.gif`.

## Conclusion
The one-step model generalises to the shifted-workspace holdout (holdout MSE is no worse than CV validation) and cuts the
copy-last-frame error about 6×. The paddle is predicted well even open loop (< 5 cm after 2.5 s). The puck is the weak part:
~1.7 cm one step ahead, and the error compounds after paddle contacts, about 8 cm after 0.5 s and > 40 cm after 2.5 s, so
long open-loop puck predictions are not reliable. Single training seed per fold; no architecture or regularisation tuning.

## Next
- Regularisation (dropout / weight decay) or multi-step (rollout) training loss to reduce early overfitting and compounding.
- Compare with a 4-frame state to see how much the 50-step window contributes.
