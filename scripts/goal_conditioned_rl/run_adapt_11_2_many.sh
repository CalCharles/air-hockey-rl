#!/usr/bin/env bash
# Many-target spec 11.2 (adapt_warm_jg0_dr.py --matched-control): for each of the 12 box-A runs (4 arms x 3 seeds)
# and each in-distribution target, from the saved warm buffer: before eval, append_target (20k target-sim steps on
# the LEFT goals, 2000 updates) and a matched no-target control append_dr (20k box-A DR steps, 2000 updates, own
# seed), each evaluated on that target (15 LEFT + 15 RIGHT goals x LAUNCHES launches). Round-robin over GPUs, no MPS.
# A crashed run is retried (it resumes at the first unfinished target / condition).
#
#     scripts/goal_conditioned_rl/run_adapt_11_2_many.sh
#     TARGETS_FILE=... ROOT=... ARMS="ctx_critic" SEEDS="0" GPUS="0" scripts/goal_conditioned_rl/run_adapt_11_2_many.sh
# Summary: .venv-jax/bin/python -m scripts.goal_conditioned_rl.summarize_adapt_11_2_many --root $ROOT
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=${SRC:-runs/crl/jg0_drfeas}
BUF=${BUF:-runs/crl/adapt_11_2_warm2}
ROOT=${ROOT:-runs/crl/adapt_11_2_many}
TARGETS_FILE=${TARGETS_FILE:-$ROOT/targets_id50.json}
SEEDS=(${SEEDS:-0 1 2})
ARMS=(${ARMS:-baseline oracle_actor_critic ctx_critic ctx_actor_critic})
GPUS=(${GPUS:-0 1 2 3})
LAUNCHES=${LAUNCHES:-10}
WORKERS=${WORKERS:-5}
TRIES=${TRIES:-3}
PY=.venv-jax/bin/python
mkdir -p "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
unset VIRTUAL_ENV PYTHONPATH

run_one() {  # gpu name
  local gpu=$1 name=$2 out=$ROOT/$2 try
  mkdir -p "$out"
  for try in $(seq 1 "$TRIES"); do
    if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$name] done $(date +%H:%M)"; return 0; fi
    CUDA_VISIBLE_DEVICES=$gpu $PY -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run "$SRC/$name" --out "$out" \
      --targets-file "$TARGETS_FILE" --all-targets --conditions append_target append_dr --matched-control \
      --final-eval-only --launches "$LAUNCHES" --env-workers "$WORKERS" \
      --load-replay "$BUF/$name/warm_replay.npz" >> "$out/stdout.log" 2>&1
    rc=$?
    if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$name] done $(date +%H:%M)"; return 0; fi
    echo "[$name] attempt $try exited with $rc at $(date +%H:%M); see $out/stdout.log"
    sleep 30
  done
  echo "[$name] FAILED after $TRIES attempts"
  return 1
}

echo "launching on $(hostname) at $(date) -> $ROOT (targets $TARGETS_FILE, GPUs ${GPUS[*]}, launches $LAUNCHES)"
pids=(); i=0
for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do
    gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
    run_one "$gpu" "${arm}_s$seed" &
    pids+=($!); sleep 5
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done at $(date) (failures: $fail)"
$PY -m scripts.goal_conditioned_rl.summarize_adapt_11_2_many --root "$ROOT" || true
exit $fail
