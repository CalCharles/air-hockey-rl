# Adaptation learning-rate probe (oracle_actor_critic_s0 on s2_0, 50k target steps)

- **Date**: 2026-12-11 11:37–13:02 CST
- **Status**: done
- **Question** (user): the highest actor / critic learning rate that changes the policy faster during adaptation
  without becoming unstable.
- **Recipe**: the S2 adaptation of [2026-12-11_00-13](2026-12-11_00-13_crl-s2s-s2-adaptation-200k.md) (append_target,
  warm replay, 10 lanes, update-to-data 0.1) cut to 50k target steps (5k updates); one run per setting, one seed, one
  target; evals at 0, 10k, 20k, 30k, 40k, 50k (target LEFT / RIGHT 20 launches × 15 goals = 300 episodes per side,
  s.e. ≈ 2.5 points; source val_id 560 episodes).
- **Code**: `adapt_warm_jg0_dr.py --lr-actor / --lr-critic / --lr-alpha` (alpha follows the actor unless given);
  `jg0.py` `_Head.update` scales each module's Adam update by `config['lr_scale']` (Adam's step is linear in lr, so
  this equals training that module at lr × scale; absent = unchanged). Critic = sa_encoder + g_encoder.
- **Runs**: `runs/crl/s2s_lr_probe/<name>/` (driver `run_probe.sh`, `run_probe2.sh`), one extra job on each of midi-02
  GPUs 1–3 next to the queue's jobs.

## Results (hit10 %, before: L 24.0 / R 19.7 / source 58.2)

| actor / critic / alpha lr | training | LEFT peak (step) → 50k | RIGHT 50k | source 50k |
|---|---|---|---|---|
| 3e-4 / 3e-4 / 3e-4 (current) | smooth | 29.7 (30k) → 28.0 | 16.7 | 67.5 (peak 75.2 at 20k) |
| 1e-3 / 1e-3 / 1e-3 | smooth | 27.7 (20k) → 25.0 | 11.3 (9.0 at 30–40k) | 55.7 |
| 3e-3 / 3e-3 / 3e-3 | smooth losses | 24.0 → 24.0 (no gain) | 10.7 | 39.1 (39.5 by 10k) |
| 1e-2 / 1e-2 / 1e-2 | **diverged**: alpha 2.7e10 at 5k, 60–100 % skipped updates | 18.0 | 9.0 | 24.6 (stopped at 15k) |
| 1e-2 / 1e-2 / 3e-4 | **collapsed**: entropy −13, critic loss up | 17.3 | 10.0 | 26.4 |
| 3e-3 / 3e-4 / 3e-3 (actor only) | smooth | 28.0 (30k) → 24.7 | 14.3 | 49.5 |
| 1e-2 / 3e-4 / 1e-2 (actor only) | smooth | 22.7 → 20.3 | 15.7 | 48.4 |
| 1e-2 / 3e-4 / 3e-4 (actor only, alpha fixed) | smooth | 29.3 (40k) → 25.0 | 16.3 | 50.0 |
| 3e-4 / 3e-3 / 3e-4 (critic only) | smooth | **33.0 (40k) → 32.3** | 11.3 | 55.2 (42.3 at 40k) |
| 3e-4 / 1e-2 / 3e-4 (critic only) | **collapsed** at the first eval: critic loss 7.8 → 13.7 | 17.0 | 9.7 | 24.8 |

- **The critic sets the limit.** Critic lr 1e-2 collapses with any actor lr (to the same 17 / 9 / 25 % state); the
  1e-2-everything divergence is the critic collapse plus alpha blowing up (alpha follows the actor lr there).
- **Highest usable: critic 3e-3 with actor 3e-4** (10× the critic): the only setting with a clearly faster LEFT gain
  (33 vs 27–30 % for the reference), but RIGHT falls 19.7 → 11.3 and source is noisier (42–55 vs 67–75 %), i.e.
  faster fitting of the adapted goals with more overfitting / forgetting.
- **A higher actor lr does not help**: actor-only 3e-3 / 1e-2 give no faster LEFT gain and erode source; raising both
  to 1e-3 or 3e-3 only adds forgetting (both 3e-3: source 58 → 39 within 10k with stable-looking losses, so loss
  curves alone do not show this damage).
- Caveat: one seed, one target, s.e. ≈ 2.5 points per eval; the critic-3e-3 gain (+5 points over the reference at
  40–50k) needs seeds / targets before it is relied on.
