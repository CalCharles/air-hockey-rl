# Plan: how CRL's representation forms when training commands one left goal (from scratch)

- **Date**: 2026-12-11 17:30 CST (plan; not started, waiting for the user's go)
- **Status**: plan
- **Related**: specialists of [2026-12-09_14-45](2026-12-09_14-45_crl-s2s-round1-pretrain-warm-specialists.md);
  adaptation runs [2026-12-11_00-13](2026-12-11_00-13_crl-s2s-s2-adaptation-200k.md)
- **Goal picture**: `runs/crl/s2s_repr/faceoff_goals.png`

## Question and hypothesis

Question (user): does training on one task (a left goal) shape the representation for another task (the mirror-image
right goal)? Seen from scratch, where the representation must change, unlike adaptation.

**Hypothesis (user)**: training only on the left goal changes the representation for the left goal and not for the
right goal. Concretely:

- LEFT: left hit10 rises to ~90–100 % (the clean-sim specialists reach 92–98 %, and one goal is easier); along a
  successful left trajectory the critic score f(s, a, g_L) develops a clear gradient (score increasing as the puck
  approaches g_L), visible in the t-SNE colouring.
- RIGHT: right hit10 stays low; along a successful right trajectory f(s, a, g_R) stays flat / unstructured.

What would go against it: the right-goal score developing the same gradient and / or right hit10 rising. A known
mechanism for that: hindsight relabelling trains the critic (and actor) on wherever the puck actually goes, whatever
is commanded, so right-side outcomes can be learned without commanding the right goal (logged below).

## Setup

- **Environment**: clean sim (hist_len 1, no puck noise, action latency 0) with the physics of target **s1_id_0**
  (the parameters in `runs/crl/s2s/specialists/s1_id_0_s0/config.yaml`), no domain randomization.
- **Agent**: baseline CRL (jg0, no context, ctx_dim 0), same configuration as the round-1 specialists (4 critic heads,
  lr 3e-4, ...), from scratch, **1 seed** (0).
- **Goals** (mirror-symmetric face-off circle centres from the real-table image, table frame, metres):
  - g_L = (x −0.668, y −0.239): the **only commanded goal**, every training episode, from step 0 to the end.
  - g_R = (x −0.668, y +0.239): **evaluation only**, never commanded during training.
  - Hindsight relabelling is unchanged (standard CRL).
- **Length**: up to 10M environment steps (stop earlier at the user's call; ≥ 5M expected).
- **Checkpoints**: step 0 (untrained) and every 500k steps: up to 21 full checkpoints (~0.4 GB each, ~8 GB, on
  /datastor2 under `runs/crl/s2s_repr/`).

## Measurements at every checkpoint

1. **Train / test curves**: hit10 (also hit5, min distance) commanding g_L (train) and g_R (test), 50 launches each,
   in the s1_id_0 physics.
2. **Probe trajectories** (fixed once, saved to disk, reused at every checkpoint): from the s1_id_0 specialist (best
   checkpoint) in the same physics, one successful episode commanding g_L and one commanding g_R (the first success in
   a fixed seed order; states, actions, goal saved).
3. **Score along each trajectory**: f(s_t, a_t, g) = φ(s_t, a_t)·ψ(g) with the learner's own score function, averaged
   over the 4 critic heads, for every (state, action) of the trajectory and its own goal.
4. **t-SNE**, one for the left trajectory and one for the right: φ(s_t, a_t) of the trajectory's own states and
   actions (concatenated over the 4 heads, matching the averaged score), perplexity ~10, fixed seed, each checkpoint
   initialised from the previous checkpoint's layout so pictures are comparable. Each point coloured by its score in
   two ways, side by side: (a) one colour scale shared by all checkpoints and both goals (shows magnitude, comparable
   left vs right); (b) rank within the plot (shows only whether the score rises toward the goal).
5. **Score vs time step** along each trajectory, one line per checkpoint (the gradient prior as a curve).
6. **Relabelling diagnostic**: per training round, the share of hindsight goals that fall in the right half (y > 0).

## Scheduling

At the front of the line on midi-02 GPU 1 (next to the one capped queue job there; S1-OOD / S1-ID continue on GPUs
2–3). ~1.5 h to 10M plus ~30 s of evaluation and plotting per checkpoint.

## Run log

(not started)
