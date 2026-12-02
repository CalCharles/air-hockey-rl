#!/usr/bin/env bash
# CRL + DR context-encoder precursor (spec section 11.1): all arms x seeds at once on ONE GH200 under CUDA MPS.
#
#     scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh                          # 4 arms x seeds 0 1 2
#     ARMS="baseline ctx_actor_critic" SEEDS="0" scripts/goal_conditioned_rl/mps/run_jg0_dr_context_mps.sh
#     EXTRA="matmul_precision=high total_steps=30000000" ...                             # --set overrides, all runs
#     ROOT=runs/crl/jg0_dr_context_x DRY_RUN=1 ...
#
# Each run: train -> final eval (best + final policy on test_id / ood_all / ood_axis / nominal) in its run dir
# $ROOT/<arm>_s<seed>/. Finished runs (all_done in train.log) are skipped. There is no resume: an unfinished run
# restarts from scratch. Afterwards: scripts/goal_conditioned_rl/summarize_jg0_dr_context.py --root $ROOT
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=${ROOT:-runs/crl/jg0_dr_context}
CFGDIR=${CFGDIR:-configs/crl/jg0_dr_context}  # Phase 2 feasible-DR configs: configs/crl/jg0_dr_context_feasible
ARMS=(${ARMS:-baseline ctx_critic ctx_actor_critic oracle_actor_critic})
SEEDS=(${SEEDS:-0 1 2})
EXTRA=(${EXTRA:-})
PY=.venv/bin/python
if [ -n "${DRY_RUN:-}" ]; then
  for arm in "${ARMS[@]}"; do for s in "${SEEDS[@]}"; do
    echo "$PY -m scripts.goal_conditioned_rl.train_jg0_dr --config $CFGDIR/$arm.yaml --seed $s" \
         "--run-dir $ROOT/${arm}_s$s ${EXTRA[*]:+--set ${EXTRA[*]}}"
  done; done
  exit 0
fi
mkdir -p "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
export XDG_CACHE_HOME=/tmp/${USER}_cache MPLCONFIGDIR=/tmp/${USER}_mpl
unset VIRTUAL_ENV PYTHONPATH

# MPS daemon (pipe dir must stay short). Detect it by its pid file, not pgrep (pgrep -f matches this shell's own
# command line).
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-$USER/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-$USER/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] && ps -p "$(cat "$CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid" 2>/dev/null || echo 0)" > /dev/null 2>&1; then
  echo "MPS control daemon already running"
else
  nvidia-cuda-mps-control -d
  sleep 2
  echo "MPS started (pipe $CUDA_MPS_PIPE_DIRECTORY)"
fi

run_one() {
  local arm=$1 seed=$2 run=$ROOT/$1_s$2
  mkdir -p "$run"
  if grep -q '"all_done": true' "$run/train.log" 2>/dev/null; then echo "[$arm s$seed] already done"; return 0; fi
  rm -f "$run/train.log"
  local sets=()
  [ ${#EXTRA[@]} -gt 0 ] && sets=(--set "${EXTRA[@]}")
  $PY -m scripts.goal_conditioned_rl.train_jg0_dr --config "$CFGDIR/$arm.yaml" --seed "$seed" \
    --run-dir "$run" "${sets[@]}" > "$run/stdout.log" 2>&1 || { echo "[$arm s$seed] FAILED, see $run/stdout.log"; return 1; }
  echo "[$arm s$seed] done $(date +%H:%M)"
}

echo "launching ${ARMS[*]} x seeds ${SEEDS[*]} on $(hostname) at $(date) -> $ROOT"
pids=()
for seed in "${SEEDS[@]}"; do for arm in "${ARMS[@]}"; do
  run_one "$arm" "$seed" &
  pids+=($!)
  sleep 15  # stagger start-up (XLA compile, env workers)
done; done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done at $(date) (failures: $fail)"
$PY -m scripts.goal_conditioned_rl.summarize_jg0_dr_context --root "$ROOT" || true
exit $fail
