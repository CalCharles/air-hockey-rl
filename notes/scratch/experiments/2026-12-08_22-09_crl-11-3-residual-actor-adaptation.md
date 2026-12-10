# Spec 11.3: residual-actor adaptation of the box-A DR CRL policies (existing vs fresh critic), LEFT adapted / RIGHT held out

- **Date**: 2026-12-08 22:09 UTC start (16:09 CST; midi-02 GPUs 1–2 + midi-03 GPUs 0–1, RTX A5500), done 17:04 CST
- **Status**: done
- **Follows**: [2026-12-03_08-39](2026-12-03_08-39_crl-11-2-many-targets-matched-control.md) (11.2, many targets: the
  full-network update this run is compared against)
- **Run dirs**: `runs/crl/adapt_11_3/{existing,fresh}/<arm>_s<seed>/{results.json,adapt.log,stdout.log}`,
  `runs/crl/adapt_11_3/{summary.md,plots/source_vs_target.png,plots/delta.png}`, launcher logs
  `runs/crl/adapt_11_3/launcher_midi-0{2,3}.log`; smoke test `runs/crl/adapt_11_3_smoke/`
- **Code**:
  - `scripts/goal_conditioned_rl/residual_ctx.py` (new: frozen base actor + residual actor, critic existing / fresh)
  - `scripts/goal_conditioned_rl/adapt_warm_jg0_dr.py`, new flags `--residual-scale`, `--critic {existing,fresh}`,
    `--check-residual-init`
  - `scripts/goal_conditioned_rl/run_adapt_11_3.sh` (launcher; `JOBS=` for per-host placement)
  - `scripts/goal_conditioned_rl/summarize_adapt_11_3.py` (tables + figures)
- **Env**: `.venv-jax` -> `/datastor2/rohanp/envs/air-hockey-rl/.venv-jax` (rebuilt from `requirements-jax.txt` without
  torch / CUDA-13 wheels; the lovelace env is not reachable from the midi machines)

## Question
In TD3, a frozen base actor plus a small residual actor was what made fine-tuning on a new domain work. Does the same
idea let a DR-trained CRL (generalist, goal-conditioned) policy adapt to new dynamics with 20k target steps on the
LEFT goals, and does the correction carry over to the held-out RIGHT goals? This is the project hypothesis
(fine-tuning on a subset of tasks improves withheld tasks) tested with a different update rule than 11.2.

## Setup
Identical to 11.2's `append_target` except for what is trained:
- **Policy:** the pretrained actor is frozen as the base. A residual network (same ResidualMLP trunk, same inputs:
  state (+ h in the h → actor arm) and goal) with a zero-initialised output layer shifts the base's pre-tanh mean:
  `loc = base_loc + 0.15 · tanh(r)`, std from the base. At step 0 the policy is exactly the pretrained one. The base's
  parameters are restored after every Adam step (momentum cannot move it); the residual has its own Adam.
- **Critic, two versions (both trained during adaptation):**
  - **11.3b, existing:** pretrained φ / ψ, checkpoint Adam state continued (as 11.2).
  - **11.3a, fresh:** φ / ψ re-initialised, fresh Adam state for the whole head (alpha kept), as in the TD3 recipe.
    Because these policies have 4 ensemble heads and the critic picks the head at act time, a fresh critic already
    changes the policy before any update (smoke: baseline_s0 on id000 38.0 / 34.7 → 29.3 / 38.7).
- **Unchanged from 11.2:** box-A best checkpoints and their saved warm buffers (`runs/crl/adapt_11_2_warm2`), context
  encoder trained (encoder arms), 20k target-sim steps on the LEFT goals (10 lanes × 2000, one 100-step pre-roll per
  lane) appended to the warm FIFO replay, 2000 updates, final eval 15 LEFT + 15 RIGHT goals × 10 launches, the same
  per-target collection / training seeds as 11.2 (`--matched-control` seeding, append_target only).
- **Scale:** arms baseline / h → critic / h → actor + critic (oracle dropped), seeds 0–2, targets id000–id005 (first
  6 of 11.2's 50 in-distribution targets) → 2 × 3 × 3 × 6 = 108 adaptations, 18 processes (4–5 per GPU). 55 min.
- **Comparisons:** source = 11.2's reference (34 of each run's training environments, lovelace); before = re-measured
  in every 11.3 run on midi; full update = 11.2's append_target on the same run and target (lovelace). No new
  matched no-target control.
- **Checks:** zero-init residual eval = before (`--check-residual-init`, smoke): baseline_s0 identical, h → actor +
  critic s0 off by one RIGHT episode of 150. Before on midi vs lovelace: LEFT −0.2 ± 0.5, RIGHT +0.1 ± 0.4 points
  (9 runs × 6 targets), so mixing the two machines' numbers is fine.

## Results
Full tables: `runs/crl/adapt_11_3/summary.md`. hit10 %, per run mean over 6 targets, mean ± std err over 3 seeds,
pooled = 9 deployable runs; CIs are t 95 % over runs.

![](../../../runs/crl/adapt_11_3/plots/source_vs_target.png)

| (pooled, 9 runs) | LEFT | RIGHT |
|---|---|---|
| source | 82.7 ± 1.7 | 83.2 ± 2.6 |
| before | 65.2 ± 1.9 | 65.7 ± 2.8 |
| residual, existing critic | 64.4 ± 3.0 | 62.3 ± 3.1 |
| residual, fresh critic | 56.1 ± 2.8 | 57.4 ± 2.8 |
| 11.2 full update | 63.4 ± 1.8 | 57.8 ± 2.1 |

Δ = adapted − before (pooled): existing −0.8 [−6.1, +4.5] LEFT, −3.2 [−7.0, +0.6] RIGHT; fresh −9.0 [−14.7, −3.3] /
−8.5 [−12.5, −4.4]; 11.2 full update −2.0 [−8.3, +4.4] / −7.8 [−14.3, −1.2].
Residual existing − full update: LEFT +1.0 [−5.7, +7.7], RIGHT +4.5 [−1.8, +10.8] (6 / 9 runs and 6 / 6 targets > 0).

Per arm (Δ vs before, LEFT / RIGHT): h → critic with the existing critic is the only cell that improves, +4.6
[+3.9, +5.3] / +1.1 (3 / 3 seeds positive on LEFT, 5 / 6 targets); baseline +0.7 / −2.8; h → actor + critic −7.9
[−14.3, −1.5] / −8.0 (worse than the full update there, −2.0 / −9.4).

These 6 targets are hard: before is 17.5 points below source (over all 50 targets in 11.2 the gap was ~2), so there
is real room to recover here; no condition recovers it (residual existing ends 18.3 / 20.9 below source).

## Conclusion
- **Fresh critic (TD3-style) fails, as expected for CRL:** worse than before on both sides in every arm (pooled
  −9.0 / −8.5, both CIs exclude 0; 0 / 9 runs positive on RIGHT). Throwing away the contrastive representation costs
  more than 2000 updates on 20k target steps can rebuild.
- **Existing critic: no reliable gain over before, but less damage to the held-out goals than a full update.** Pooled
  it is flat on LEFT (−0.8) and slightly down on RIGHT (−3.2, CI touches 0), versus the full update's −7.8 on RIGHT.
  Residual − full on RIGHT is +4.5 (CI [−1.8, +10.8], positive on all 6 targets): weak evidence that freezing the
  base protects the untrained goals, not that the residual transfers an improvement to them.
- **Only h → critic + residual (existing) improves LEFT** (+4.6, all seeds), with RIGHT flat (+1.1). Giving h to the
  actor makes the residual worse (−7.9 / −8.0); a residual reading a 150-d context from scratch may be too much to
  learn in 2000 updates.
- The hypothesis (adapting on LEFT improves held-out RIGHT) is **not supported** by this run: no condition raises
  RIGHT above before by more than ~1 point.
- Limits: 3 seeds × 6 targets; no matched no-target control for the residual, so drift from extra critic updates is
  not separated out (11.2's control drifted ~−5 points); residual_scale 0.15 and lr 3e-4 untuned; per-arm CIs use 2
  degrees of freedom.

## Next
- h → critic + residual (existing critic) on more targets (the rest of the 50) to confirm the +4.6 LEFT gain, with a
  residual-specific no-target control.
- Residual without h for the h → actor arm (base reads h, residual does not), and residual_scale / lr sweeps.
- Freeze the critic as well (train only the residual) to test whether critic drift is what pulls RIGHT down.
