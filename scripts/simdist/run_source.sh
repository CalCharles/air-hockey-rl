#!/usr/bin/env bash
# SimDist steps 1 + 2, all in the clean source sim (foreground; meant for tmux):
#   1. TD3 experts, 5 seeds at once on GPUs 0 / 1 (clean_upper, gamma 0.995, 1M steps)
#   2. pick the best expert -> 4M steps of pretraining data -> world model -> zero-shot evals
#      (expert / world-model policy / MPPI in the source and the target sim)
# Prints the step-3 command (online adaptation in the target sim) at the end. ~2 h.
# Log: runs/simdist/clean_to_hist4.log. Resume a stage: STAGE=select|data|wm|zeroshot.
#
#   bash scripts/simdist/run_source.sh
#   SEEDS="0 1 2" GPUS="2 3" ROOT=runs/simdist/other bash scripts/simdist/run_source.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

export SEEDS=${SEEDS:-0 1 2 3 4}
export GPUS=${GPUS:-0 1}
export ROOT=${ROOT:-runs/simdist/clean_to_hist4}
mkdir -p "$ROOT"
bash scripts/simdist/run_pipeline.sh 2>&1 | tee -a "$ROOT.log"
