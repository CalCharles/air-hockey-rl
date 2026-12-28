# Reproducing the S2 sweep

Run the [training](../../../../scripts/goal_conditioned_rl/s2_online.py) and [summary](../../../../scripts/goal_conditioned_rl/s2_online_summary.py) modules from the repository root. The run used base commit `79238f30b39c775c45778d07a5d03e8883df5f42` with the scripts on this branch. The run archive is `/datashelf1/mrudolph/s2td3_28/`. Training used the project's Python 3.11 environment, PyTorch 2.8.0+cu128, NumPy 2.2.6 and msgpack 1.2.4 for CRL import. Summaries additionally use pandas 3.0.3 and matplotlib 3.10.9. The training hosts were sp1, sp2 and sp3, all with Quadro RTX 6000 GPUs. The task lists in the archive’s `experiment/` give the batch commands on those hosts and the per-job logs identify the GPU. Path prefixes in those commands were node-local staging directories.

## Files

- `summary.csv`, `by_target.csv` and `runs.csv` report mean episode return. The last table records transition counts, actual actor updates, contact counts and the initial collector's reward per step. `contrasts.csv` has paired differences of final returns, computed left arm minus right arm. `warmup_pairs.csv` compares hashes of the initial data between relevant arms.
- `checkpoints.csv` includes the source Adam counts and per-run action diagnostics. Actions come from the initial and learned actors on the same 1,000 states taken at stride 5 from that run's initial 5,000 steps. For CRL the command is center in both. Saturation is the fraction of deterministic action components with absolute value at least 0.99.
- `source/{task,fit}/` contains source learning curves, periodic checkpoints and the selected `transfer.pt`. The original CRL checkpoint is `final_policy.msgpack`.
- `targets/s2_<target>_<arm>_<seed>/` contains each policy, e.g. `targets/s2_0_B_0/trained.pt`. Each bundle stores actor, critics, target networks, Adam tensors and target update counts. The checkpoint uses this harness's format. `warm_critics.pt` and `actor_at_*.pt` are intermediate state dictionaries. `result.json` has the evaluations and all training episode records. `replay.npy` stores 34,000 consecutive float32 rows in this order, with inclusive column indices.

| Columns | Field |
| --- | --- |
| 0–29 | Current observation |
| 30–31 | Previous action |
| 32–33 | Executed command before simulated action latency |
| 34 | Juggling reward |
| 35 | Terminated |
| 36–67 | Next observation with current action appended |
| 68 | Grid index, −1 for random behavior, 17 as a placeholder for task TD3 |
| 69 | Episode end including truncations and phase cuts |

## Loading a policy

```python
from pathlib import Path
from scripts.goal_conditioned_rl.s2_online import load_actor, action

root = Path("/datashelf1/mrudolph/s2td3_28")
actor = load_actor(root / "targets/s2_0_B_0/trained.pt")
# states is an N by 32 batch of policy_state(observation, previous_command).
commands = action(actor, states)
```

## Training and analysis

Use a new output directory on a GPU host. Set `OUT` to that directory, copy [dr_sets.json](dr_sets.json) into it and point `CRL` to the archived `final_policy.msgpack`. Set one visible GPU per process. Existing completed target jobs are skipped. The source modes write their own checkpoints.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
runner=(.venv/bin/python -m scripts.goal_conditioned_rl.s2_online --root "$OUT" --crl "$CRL")
"${runner[@]}" --mode smoke
"${runner[@]}" --mode source --arm fit
"${runner[@]}" --mode source --arm task
for seed in 0 1 2; do
    for arm in A B C D E F G H; do
        for target in s2_0 s2_1 s2_2 s2_3 s2_4; do
            "${runner[@]}" --mode target --arm "$arm" --seed "$seed" --target "$target"
        done
    done
done
.venv/bin/python -m scripts.goal_conditioned_rl.s2_online_summary "$OUT" --audit
```

For the archived data, the last command alone rebuilds the tables and plot with `OUT=/datashelf1/mrudolph/s2td3_28`. The audit checks the intended run grid, target counts and episode boundaries, reward totals, terminal flags, replay continuity, fixed evaluation seeds, update counts and all-layer actor changes. The recorded evaluation uses the last saved and reloaded policy. The audit does not interact with a target simulator.
