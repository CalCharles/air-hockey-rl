# Repository reference

The [experiment logbook](experiment_logbook.md) links each study to its methods, figures and data. The [agent logbook](agent_logbook.md) records the work and how to resume it.

**CRL dynamics adaptation · 2026-12-30 · Complete.** A two-step forecast fitted on 5,000 transitions improved frozen CRL on all ten randomized simulators. On the calibrated simulator it increased hits without improving the score. See [E095](experiment_logbook.md#e095) for the paired comparison.

**S2 sustained juggling · 2026-12-29 · Complete.** All 15 target runs and three proxy controls finished evaluation. Across the five S2 simulators, averaging checkpoints raised 500-second rally survival from 17.6% (264/1,500) to 55.2% (828/1,500). Only 1 of 300 rallies on S2_0 and 27 of 300 on S2_3 lasted the full 500 seconds. See the [per-target results and survival curves](../notes/scratch/experiments/2026-12-29_05-11_s2-sustained-oracle.md).

The initial repository review took place on 2026-10-21. These compact working notes complement the [detailed documentation](../notes/docs/index.md).

Read in this order:

1. [Architecture and code map](architecture.md): environment, observations, learning, deployment, and system identification.
2. [Workflows](workflows.md): configuration selection, commands, artifacts, and relevant tests.
3. [Caveats and research context](caveats.md): documentation drift, recent investigations, and constraints that are easy to miss.
4. [Sustained juggling](../notes/docs/training/sustained-juggling.md): continuing-task fixes, transfer-aware recipes, running GPU campaign, and monitoring commands added after the initial repository review.
5. [Clean juggling iterations](juggling-iterations.md): branch, hypotheses, adaptive experiments, GIFs, and monitoring for the subsequent clean-sensor benchmark.
6. [S2 sustained juggling oracle](s2-sustained-oracle.md) gives the cap-7,000 transfer recipe, per-target training commands and delayed evaluation protocol.

The project trains policies in Box2D for a physical UR5 air-hockey robot. Juggling is the central task; reaching, touching, puck velocity, and sparse puck-goal tasks provide other benchmarks. The main learning stack is TD3 with transformed Bellman targets, scalar-output critics, prioritized replay, and optional domain randomization, residual learning, CQL, or HER. RMA provides a separate adaptation baseline.

These notes were checked against source files and representative YAMLs. No training, robot operation, dependency installation, or test execution was performed for this documentation task. Historical experiment results below are attributed to existing writeups, not independently reproduced.

For future edits, start with [`CLAUDE.md`](../CLAUDE.md), then inspect the actual entrypoint and the selected YAML pair. Config generations and historical documentation differ; do not infer current behavior from a filename alone.
