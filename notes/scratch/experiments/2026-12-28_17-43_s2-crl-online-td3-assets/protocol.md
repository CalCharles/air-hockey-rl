# S2 juggling transfer protocol

Each trial uses a new policy and a new buffer for one noisy Box2D target. The five targets in [targets.json](../../../../configs/crl/sim2sim/targets.json) are identical to the S2 exclusions in the CRL training split. The source uses history length 1, puck noise off and zero added action latency. S2 uses history length 4, puck noise on and two control steps of latency. Both use `sysid_v2_hist4_realplant.yaml` and the same upper-half juggling reward. With one puck, the reward is one each step it spends on the far half of the table and zero otherwise. It is possible to earn points on the launch before making a paddle contact. No robot data were used.

## Source initialization

- **CRL** uses the pretrained clean `baseline_s0` actor from `/datastor2/rohanp/air_hockey_crl_backup_2026-12-07/runs/crl/s2s/pretrain/baseline_s0/`. The [physics split](dr_sets.json) is included here. The policy and CRL config are archived under `/datashelf1/mrudolph/s2td3_28/`. The deterministic head was fixed to member 0 before seeing S2 results, so task learning can update the entire actor without needing the ensemble's contrastive critics. It has 2,130,434 trainable parameters. A check on 400 state/goal pairs from an earlier replay spanning all 35 commands gave a maximum absolute component error of 0.00000364 against JAX member 0. This comparison applies only to that member. The earlier ensemble pilot used a different policy.
- **Source reward critics for CRL** were fit on 200,000 clean source transitions with the frozen center-conditioned actor, exploration noise 0.1 and 97,500 twin-Q updates. The source actor was fixed and the critic targets were updated by Polyak averaging. This uses knowledge of the reward in source simulation and serves as an ablation. Only the center collector and the source-trained TD3 actor are used for full-state transfers.
- **Task TD3** uses the original deterministic residual TD3 network with 34,498 trainable actor parameters. Train from scratch for 1M clean source transitions, using the same task reward as fine-tuning. The first 20,000 actions are uniform. Train 12 critic and 3 actor steps per 40 transitions thereafter, with actor learning rate 0.0003, critic learning rate 0.001, Gaussian exploration SD 0.1, a 100k replay and a policy refresh every 1,000 steps. This gives 294,000 critic and 73,500 actor updates. Pick the best mean return on 16 fixed clean validation launches evaluated every 100k steps. The 1M checkpoint won with 179.25/250. The frozen CRL member scored 108.125/250 there. No target rollout was used for source selection.
- Both source TD3 jobs use seed 0 and draw 40 sets of physics parameters every 40,000 steps from the saved clean training box, rejecting points inside the same held-out regions as CRL. The 250-step cap also applies to these jobs. CRL and task TD3 differ in architecture, pretraining and source budget. Each has only one source seed. The reward-informed TD3 model is a reference for the practical performance attainable with the task known ahead of time. There is no guaranteed ordering of the methods.

## Comparisons

| Arm | First 5,000 steps | Downstream actor initialization | Downstream critic initialization |
| --- | --- | --- | --- |
| A | CRL center | CRL | Fresh |
| B | CRL weighted | CRL | Fresh |
| C | CRL uniform goals | CRL | Fresh |
| D | CRL weighted | Random CRL architecture | Fresh |
| E | Uniform random actions | Random CRL architecture | Fresh |
| F | CRL center | CRL | Reward critics fit on source CRL data |
| G | Task TD3 | Task TD3 | Fresh |
| H | Task TD3 | Task TD3 | Task TD3 |

The weighted collector visits each of 35 grid goals once in randomly permuted order. It then draws one goal per episode from a 90% softmax and 10% uniform mixture. The softmax applies to the observed mean episode returns per goal divided by the larger of their standard deviation and 1. The uniform collector samples independently with replacement. The initial collector is frozen and gets Gaussian noise with SD 0.1 on each action component except for E. Goals vary only in the initial data. The center command is index 17. The downstream DirectCRL actor always gets this command, including the randomly initialized versions. The task TD3 actor has no command input. No goals are passed to the task critics.

B versus D measures actor initialization with the same collection strategy. D versus E measures collection with a randomly initialized downstream actor. B versus A or C measures goal weighting. F versus A measures transferring the fitted critics including targets and Adam state. H versus G measures full TD3 state transfer including optimizer and target states. The latter comparison cannot isolate critic transfer alone. G versus A includes both actor and collector differences. Regression checks in `warmup_pairs.csv` compare the raw first 5,000 replay rows byte for byte.

## Target learning and evaluation

The update functions are `_critic_update` and `_actor_update` from `scripts/td3/td3_online_real_finetune.py`, captured as CUDA graphs with fused Adam. All actor layers train. Each critic receives the 30-element observation and the 2-element current action. Each actor receives the observation and the previous commanded action. Batches are uniform with replacement from the growing target-only buffer. Terminal losses end bootstrapping. Time limits and phase cuts still bootstrap.

| Setting | Value |
| --- | --- |
| Collection and warmup | 5,000 frozen steps, then 25,000 critic-only updates |
| Online fine-tuning | 29,000 steps, noise SD 0.1, clip actions to [−1, 1] |
| Per episode of T steps | 5T twin-Q updates, one actor step every 20 critic updates, counter resets per episode |
| Critic and actor learning rates | 0.001 and 0.00001 |
| TD3 | Batch 512, discount 0.975, Polyak 0.005 every critic step, target noise SD 0.2 clipped to 0.5, value transform epsilon 0.001 |
| Other losses | No CQL, weight decay or behavior penalty |
| Replay | One target only, all 34,000 training steps retained |
| Evaluation | Ten deterministic matched launches immediately before adaptation and ten after reloading the last checkpoint. Each launch lasts up to 250 steps. |
| Maximum allocation | 34,000 training and up to 5,000 evaluation steps per independent policy, at most 39,000 total |

The task-trained actor-only run starts with fresh optimizers and copies the actor into its target. F and H carry over both target networks and both Adam states, with the frozen source CRL actor's Adam counters still at zero in F. The actor optimizer in H carries 73,500 prior steps. No source replay is mixed in. There is no target checkpoint selection or cross-trial data recycling.

The older real TD3 recipe loads a full training state. Some historical runs learned from the first episode and the checked-in YAML defaults to 20 warm episodes. Here every method uses the same fixed 5,000 steps and extra critic-only fitting to make fresh critics viable. This changes the warm start even in H. Episodes cap at 250 steps, retain short episodes and allow a final cut at the phase boundary. Total updates are exactly 170,000 twin-Q steps, with the number of actor steps determined by the episode lengths. These are S2 proxy experiments.

Each seed chooses separate launch sets. Launches match within a target and seed across methods and before/after. A trial's score is its mean undiscounted episodic return. Arm means give equal weight to all 15 target/seed pairs. Differences are paired by target and seed. Results describe five fixed environments with three adaptation seeds each, all sharing their source checkpoint. They do not measure variability over source pretraining.
