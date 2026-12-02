#!/usr/bin/env bash
# Spec 11.2 with a warm replay (adapt_warm_jg0_dr.py): all arms x seeds concurrently under CUDA MPS, the two encoder
# arms twice (encoder trained / frozen), plus the specialists' eval on their own targets (the ceiling).
#
#     scripts/goal_conditioned_rl/mps/run_adapt_11_2_warm_mps.sh
#     SRC=runs/crl/jg0_drfeas ROOT=runs/crl/adapt_11_2_warm SEEDS="0" EXTRA="--updates 2000" ...
# Finished runs (all_done in adapt.log) are skipped; an unfinished one resumes per finished (condition, target),
# redoing the warm-up fill. Afterwards: scripts/goal_conditioned_rl/summarize_adapt_11_2_warm.py --root $ROOT
set -euo pipefail
cd "$(dirname "$0")/../../.."
SRC=${SRC:-runs/crl/jg0_drfeas}
SPEC=${SPEC:-runs/crl/specialists}
ROOT=${ROOT:-runs/crl/adapt_11_2_warm}
SEEDS=(${SEEDS:-0 1 2})
TARGETS=(${TARGETS:-target0 target1 target2 target3})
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

run_one() {  # name src_run extra args...
  local name=$1 src=$2; shift 2
  local out=$ROOT/$name
  mkdir -p "$out"
  if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$name] already done"; return 0; fi
  $PY -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run "$src" --out "$out" --targets "${TARGETS[@]}" "$@" \
    > "$out/stdout.log" 2>&1 || { echo "[$name] FAILED, see $out/stdout.log"; return 1; }
  echo "[$name] done $(date +%H:%M)"
}

echo "launching on $(hostname) at $(date) -> $ROOT"
pids=()
for seed in "${SEEDS[@]}"; do
  for arm in baseline oracle_actor_critic ctx_critic ctx_actor_critic; do
    run_one "${arm}_s$seed" "$SRC/${arm}_s$seed" --fill-workers 8 "${EXTRA[@]}" &
    pids+=($!); sleep 10
  done
  for arm in ctx_critic ctx_actor_critic; do
    run_one "${arm}_encfrozen_s$seed" "$SRC/${arm}_s$seed" --encoder frozen --fill-workers 8 "${EXTRA[@]}" &
    pids+=($!); sleep 10
  done
done
for t in "${TARGETS[@]}"; do  # specialists: before-eval only, on their own target
  run_one "specialist_$t" "$SPEC/${t}_s0" --targets "$t" --eval-only &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done at $(date) (failures: $fail)"
$PY -m scripts.goal_conditioned_rl.summarize_adapt_11_2_warm --root "$ROOT" || true
exit $fail
