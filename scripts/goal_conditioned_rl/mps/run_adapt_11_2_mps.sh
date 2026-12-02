#!/usr/bin/env bash
# Spec 11.2: parameter-space adaptation (left goals) of the Phase 2 box-A policies, all arms x seeds concurrently
# under CUDA MPS. One process per (arm, seed): 4 held-out targets x update budgets (adapt_jg0_dr.py defaults).
#
#     scripts/goal_conditioned_rl/mps/run_adapt_11_2_mps.sh
#     SRC=runs/crl/jg0_drfeas ROOT=runs/crl/adapt_11_2 ARMS="baseline" SEEDS="0" EXTRA="--updates 2000" ...
# Finished (arm, seed) runs (all_done in adapt.log) are skipped; an unfinished one resumes per finished
# (target, budget) from its results.json. Afterwards: scripts/goal_conditioned_rl/summarize_adapt_11_2.py --root $ROOT
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC=${SRC:-runs/crl/jg0_drfeas}
ROOT=${ROOT:-runs/crl/adapt_11_2}
ARMS=(${ARMS:-baseline ctx_critic ctx_actor_critic oracle_actor_critic})
SEEDS=(${SEEDS:-0 1 2})
EXTRA=(${EXTRA:-})
PY=.venv/bin/python
mkdir -p "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
export XDG_CACHE_HOME=/tmp/${USER}_cache MPLCONFIGDIR=/tmp/${USER}_mpl
unset VIRTUAL_ENV PYTHONPATH
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-$USER/pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-$USER/log
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if [ -S "$CUDA_MPS_PIPE_DIRECTORY/control" ] && ps -p "$(cat "$CUDA_MPS_PIPE_DIRECTORY/nvidia-cuda-mps-control.pid" 2>/dev/null || echo 0)" > /dev/null 2>&1; then
  echo "MPS control daemon already running"
else
  nvidia-cuda-mps-control -d
  sleep 2
  echo "MPS started"
fi

run_one() {
  local arm=$1 seed=$2 out=$ROOT/$1_s$2
  mkdir -p "$out"
  if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$arm s$seed] already done"; return 0; fi
  $PY -m scripts.goal_conditioned_rl.adapt_jg0_dr --run "$SRC/${arm}_s$seed" --out "$out" --env-workers 6 \
    "${EXTRA[@]}" > "$out/stdout.log" 2>&1 || { echo "[$arm s$seed] FAILED, see $out/stdout.log"; return 1; }
  echo "[$arm s$seed] done $(date +%H:%M)"
}

echo "launching ${ARMS[*]} x seeds ${SEEDS[*]} on $(hostname) at $(date) -> $ROOT"
pids=()
for seed in "${SEEDS[@]}"; do for arm in "${ARMS[@]}"; do
  run_one "$arm" "$seed" &
  pids+=($!)
  sleep 5
done; done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done at $(date) (failures: $fail)"
$PY -m scripts.goal_conditioned_rl.summarize_adapt_11_2 --root "$ROOT" || true
exit $fail
