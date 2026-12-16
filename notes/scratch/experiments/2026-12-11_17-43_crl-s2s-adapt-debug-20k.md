# S2 adaptation debug at 20k: replay mixing × critic / actor resets (baseline_s0, s2_0)

- **Date**: 2026-12-11 17:43–19:04 CST
- **Status**: done
- **Question** (user): why does S2 adaptation barely change LEFT / RIGHT behaviour; which knob moves it most?
- **Setup**: baseline_s0 (no context), final pretraining checkpoint + warm buffer, S2 target s2_0 (noisy sim), 20k
  target steps, 2k updates (UTD 0.1, lr 3e-4), evals at 0 / 5k / 10k / 20k (target LEFT / RIGHT 20 launches × 15 goals
  = 300 episodes per side, s.e. ≈ 2.5 points; source val_id 560 episodes). One seed, one target.
  - replay: `append_target` (FIFO into the 1M warm replay, uniform sampling: 0.5–2 % target rows per batch) or `mix`
    0.5 (separate target replay, half of every batch from it).
  - variants: plain; residual actor (frozen base, zero-init residual, scale 0.15) with a fresh or the existing
    critic (spec 11.3); fresh critic without residual (new: `--critic fresh` with `--residual-scale 0`: critic φ / ψ
    re-initialised, fresh Adam state, full pretrained actor keeps training).
  - append_target plain = the first 20k of the main 200k run (`runs/crl/s2s/adapt/s2/baseline_s0_s2_0`, same schedule).
- **Runs**: `runs/crl/s2s_debug/<name>/`, driver `run_debug.sh`, log `debug.log`; midi-02 GPU 1 (two lanes).
- **Code**: `adapt_warm_jg0_dr.py` `fresh_critic()` (the no-residual fresh-critic option).

## Results (hit10 %, LEFT / RIGHT / source; before 28.0 / 23.0 / 90.5)

| replay | variant | 5k | 10k | 20k |
|---|---|---|---|---|
| append_target | plain (main run) | 26.7 / 20.3 / 91.2 | 22.3 / 21.7 / 90.4 | 24.7 / 18.3 / 90.5 |
| append_target | residual + existing critic | 25.7 / 21.3 / 92.1 | 26.3 / 20.3 / 90.9 | 24.3 / 19.3 / 93.6 |
| append_target | residual + fresh critic | 26.3 / 22.0 / 75.5 | 23.0 / 21.7 / 72.9 | 24.3 / 18.0 / 75.9 |
| append_target | fresh critic, actor trains | 19.7 / 10.7 / 27.3 | 21.7 / 13.3 / 36.2 | 21.3 / 13.7 / 45.7 |
| mix 0.5 | plain | 27.3 / 18.7 / 89.5 | 26.0 / 18.7 / 86.8 | 22.3 / 20.0 / 89.3 |
| mix 0.5 | residual + existing critic | 23.3 / 22.7 / 90.0 | 24.7 / 18.0 / 88.6 | 24.0 / 21.3 / 90.5 |
| mix 0.5 | residual + fresh critic | 25.7 / 19.3 / 80.7 | 26.3 / 19.0 / 78.6 | 24.3 / 22.3 / 78.2 |
| mix 0.5 | fresh critic, actor trains | 20.0 / 12.3 / 28.4 | 21.3 / 12.0 / 45.4 | 23.0 / 14.3 / 46.8 |

Critic loss at 20k: append_target 5.59 (plain / residual-existing), 6.06 (fresh critics); mix 4.10–4.12, 4.61 (fresh).

- **No variant improves the target.** At 20k every run sits at LEFT 21–25 / RIGHT 13–22, at or below "before"
  (28 / 23); all differences except the fresh-critic drops are within ~2 s.e.
- **Replay mixing does not matter at 20k**: mix 0.5 ≈ append_target in every variant on LEFT / RIGHT, although half
  of each batch is target data (its critic loss is much lower, 4.1 vs 5.6: the small target replay is easy to fit).
- **Behaviour can move fast, but only downward**: a fresh critic under the full actor collapses source 90 → 27 % and
  RIGHT 23 → 11 % within 5k steps (recovering to ~46 % source by 20k); with the residual (scale 0.15) the damage is
  bounded (source ~76–80 %) and target is unchanged; the residual with the existing critic is indistinguishable from
  the plain update. So the updates are strong enough to change the policy; the target data just does not teach it
  anything that raises target hit10 within 20k steps (~300 short episodes at 13–24 % collection hit10).
