# Would the sim paddle replaying the real actions have hit the puck after the last real hit?

- **Date**: 2026-11-05 07:26 UTC
- **Status**: done
- **Code**: `scripts/analysis/ghost_hits/` (`ghost_sim_puck_hits.py` is the final test; run from that directory with
  `PYTHONPATH=scripts/analysis/ghost_hits:.`)
- **Outputs**: `runs/analysis/sim_vs_real/gifs_paddle_3datasets/` (75 GIFs, `index.json`, `ghost_sim_puck_hits.json`)
- **Follows**: [`2026-11-04_22-30`](2026-11-04_22-30_new-sim-vs-real-isolated-paddle-puck.md)

## Question
In the windows from the last successful real hit to the episode end, the sim paddle (the "ghost") replays the logged
actions. Would it have hit the puck back up (a juggle-counter hit) where the real robot missed? Datasets:
`eval_new_sim_T10000`, `eval_new_sim_T10000_wsshift`, and `sysid_v2_real_workspace_original_hist4_…`. That is 95
episodes, of which 75 have a successful hit and so a window.

## Method
- **Ghost paddle:** the same as the paddle GIFs. It is synced to the real paddle for 10 steps, then replays the logged
  actions open loop from the frame after the last hit. The sim is the new sim (2-step latency).
- **Swap:** 3 steps before the ghost first comes within 10.3 cm of the real puck (after the two have separated once), a
  colliding sim puck is placed at the real puck's state. Its velocity comes from a sim-gravity fit to up to 6 valid
  frames after any side-wall bounce, with rms < 3 cm (1 cm rejected 30 of 50 windows because of alternating 4 / 9 cm
  frame steps). After the logged actions run out, the sim runs on with zero actions.
- **Episode end:** the sim episode ends when the sim puck reaches the real `puck_hit_bottom` line,
  x ≥ 0.9034 (= `table_x_bot` 0.9652 − 0.0318 − 0.03). The real final puck x has a median of 0.914, which matches.
- **Hit:** a juggle-counter hit on the sim puck: contact < 10.3 cm, a puck-x direction flip (25→5 frames before vs
  5→25 after), and the 30-frame cooldown.
- **Controls:** the same procedure with the sim paddle forced onto the real paddle track every step.
  - (a) The 682 known real hits in these episodes; these should come out as hits.
  - (b) The first real-paddle contact in each window. Each was a real miss, because the window follows the last hit.

## Results (swap 3 steps before contact)
| | Windows | Judged hit |
|---|---|---|
| Ghost, all three datasets | 75 (68 judged) | **19 (25.3 % of 75; 19 / 68 judged)** |
| eval_T10000 | 20 | 7 (35.0 %) |
| wsshift | 16 | 3 (18.8 %) |
| sysid_v2 hist4 | 39 | 9 (23.1 %) |

- **Ghost outcomes:** no contact with the puck in 25 windows; no usable puck start state in 7.
- **Swap timing:** 2 steps before contact gives 24.0 %, 5 steps 28.0 %.
- **Control (a), known real hits:** 633 / 682 judged hit = **92.8 ± 1.0 %**.
- **Control (b), known real misses:** 16 / 40 judged hit = **40.0 ± 7.8 %**. Swapping 2 or 5 steps before gives
  40.0 / 41.5 %.
- **Cross-tab:** of the 19 ghost hits, 10 are windows where the real-paddle-forced sim also calls a (false) hit, 7 where
  it calls a miss, and 2 others.

### Why the sim over-calls hits on real misses
- In the miss contacts, the real puck usually just slowed (e.g. 1.3 → 0.0–0.6 m/s toward the robot) or got a short
  upward kick that came back down within 25 frames.
- The sim puck from the same contact often goes back up at 1–2 m/s.
- At 1 m/s the puck moves 5 cm per frame, and the fitted start state has 1–2 cm of error. That is enough to turn a
  glancing real contact into a full sim hit. The frictionless sim contact is also known to deflect oblique hits 1.9× too
  much (sysid `2026-09-18_23-30`).

## Conclusion
- The sim says the replayed actions would have hit in about 25 % of the windows.
- But the same test calls 40 % of real misses hits, so it cannot reliably separate a hit from a miss at contact. It does
  recognise 93 % of real hits.
- A ghost hit rate of 25 % is therefore at or below the false-hit rate, and is not evidence that the sim paddle would
  have done better.
- Sim rollouts for hit vs miss search need a better paddle–puck contact model and a better puck start state first.
