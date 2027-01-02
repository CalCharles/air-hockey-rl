# CRL zero-shot to below-table goals: rerun with a fixed 25M steps (no early stop)

- **Date**: 2027-01-01 23:05 UTC launch, training done 01:42, evals 01:45 (2027-01-02 UTC)
- **Status**: done
- **Follows**: [`2027-01-01_19-58_crl-zeroshot-below-table-goals.md`](2027-01-01_19-58_crl-zeroshot-below-table-goals.md)
  (same setup; read it for regions, metric and bars). That run's plateau early stop cut upper s1 / s4 at 8M.
- **Run dirs**: `/var/local/rohanp/crl_zeroshot/runs_25m/` (collected on p1, 15 GB). Plots:
  `/var/local/rohanp/crl_zeroshot/plots_25m/`, copied to
  [`2027-01-02_01-50_crl-zeroshot-below-25m-rerun-assets/`](2027-01-02_01-50_crl-zeroshot-below-25m-rerun-assets/).
- **Configs**: `configs/crl/zeroshot_below_25m/{base,upper,below}.yaml` (= `zeroshot_below/` with
  `total_steps: 25_000_000`, `early_stop: {}`, `train_goal_eval: true`).
- **Code**: `train_jg0_dr.py` `train_goal_eval` (35 goals drawn from the goals commanded in the last collection
  round, re-drawn each eval); `scripts/goal_conditioned_rl/pipeline_zeroshot_below_25m.sh` (wait → eval best and
  final → collect → plots → `CRL_25M_DONE` flag); `plot_zeroshot_below.py --ckpt final`,
  `plot_zeroshot_below_curves.py`, `plot_zeroshot_below_losses.py`.

## Changes from the first run

- Every run trains for exactly 25M env steps; no plateau stop.
- Checkpoints as before: best-by-val (val_id stop) and final.
- Validation = the 35 fixed uniform goals (seed 20270101, same for all seeds). Train performance = 35 goals sampled
  from the goals commanded during the latest collection round (dashed curves).
- Every bar is reported for both the **final** checkpoint (no selection) and the **best** checkpoint.

## Results (stop %, 2240 distinct-launch items per policy, mean ± s.e. over 5 seeds)

| bar | final ckpt | per seed s0–s4 | best ckpt | per seed s0–s4 | first run (best, early stop) |
|---|---|---|---|---|---|
| upper on upper (reference) | 86.1 ± 1.4 | 87.4, 82.4, 87.5, 89.9, 83.1 | 88.7 ± 0.8 | 87.4, 87.4, 88.8, 91.7, 88.1 | 81.4 ± 3.6 |
| below on below (ceiling) | 95.6 ± 0.6 | 96.6, 93.3, 95.4, 96.0, 96.5 | 96.3 ± 0.2 | 96.5, 96.9, 96.0, 96.5, 95.7 | 95.0 ± 0.5 |
| **upper on below (zero-shot)** | **91.2 ± 2.1** | 88.3, 91.0, 95.0, 96.4, 85.2 | **93.2 ± 1.6** | 88.3, 90.4, 96.5, 96.2, 94.5 | 75.7 ± 11.7 |
| goal-ignoring floor | 8.8 ± 1.1 | 8.2, 9.9, 8.0, 12.4, 5.6 | 7.2 ± 0.7 | 8.2, 8.1, 4.9, 8.6, 6.3 | 6.5 ± 0.9 |
| do-nothing | 0.4 | | 0.4 | | 0.4 |

Best checkpoint at (M steps): upper s0–s4 25 / 24 / 18 / 21 / 13; below 16 / 5 / 13 / 21 / 21.

**Curves** ([`zeroshot_below_train_curves.png`](2027-01-02_01-50_crl-zeroshot-below-25m-rerun-assets/zeroshot_below_train_curves.png),
[`zeroshot_below_loss_curves.png`](2027-01-02_01-50_crl-zeroshot-below-25m-rerun-assets/zeroshot_below_loss_curves.png)):
- Upper val stop climbs from ~65 % at 5M to 85–92 % by 20–25M and is still noisy at the end (±5 points between
  evals); it's flattening but not clearly converged. Hit10 saturates at ~95 % by 4M.
- Train-goal (dashed) and val (solid) curves overlap for every run: no overfitting to the commanded goals.
- Below runs converge at ~95 % by 5M.
- Losses: the upper critic/actor losses are flat after ~8M; val mean closest distance flat at ~4 cm after 5M.

## Conclusion

- **With full-length pretraining, CRL zero-shot to below-table goals reaches 91–93 % stop, within ~3–4 points of
  the specialist ceiling (95.6–96.3 %), and all 5 seeds transfer (85–96 %).** The first run's two failing seeds
  (59 / 38 %) were an artefact of the early stop.
- Zero-shot is *higher* than the upper specialists on their own upper goals (91–93 vs 86–89 %): below-table goals
  are easier (slower puck near the paddle), not out of reach.
- The hypothesis "CRL can't zero-shot to goals outside the commanded region" is **rejected for this shift**. It's an
  easy shift (same dynamics, goals the pretraining behaviour visits often); a harder test needs goals/rewards the
  behaviour rarely visits.
- Upper specialists top out at ~86–89 % stop, not 95 %: the ~95 % expectation matches hit10, not stop.

## Next

- Hindsight-goal coverage of the below region in the upper replay (why the shift is easy).
- A harder shift (rarely visited goals, or a reward instead of a goal; see `notes/scratch/cvl_zero_shot_plan_review.md`).
