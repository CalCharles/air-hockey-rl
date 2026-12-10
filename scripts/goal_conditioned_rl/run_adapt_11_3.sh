#!/usr/bin/env bash
# Spec 11.3: residual-actor adaptation (adapt_warm_jg0_dr.py --residual-scale, residual_ctx.py). Like 11.2's
# append_target (20k target-sim steps on the LEFT goals appended to the saved warm buffer, 2000 updates, final eval
# on 15 LEFT + 15 RIGHT goals x LAUNCHES), with the base actor frozen and a zero-init residual actor trained, for
# critic = existing (11.3b) and fresh (11.3a). Same per-target condition seed as 11.2 (--matched-control). One process
# per (critic, arm, seed), round-robin over GPUs. A crashed run is retried (resumes at the first unfinished target).
#
#     GPUS="0 1 2 3" scripts/goal_conditioned_rl/run_adapt_11_3.sh
#     JOBS="0:existing:baseline_s0 1:fresh:ctx_critic_s2" scripts/goal_conditioned_rl/run_adapt_11_3.sh  (per host)
#     ROOT=runs/crl/adapt_11_3_smoke TARGETS="id000" ARMS="baseline" SEEDS="0" CRITICS="existing" GPUS="0" ...
set -uo pipefail
cd "$(dirname "$0")/../.."
SRC=${SRC:-runs/crl/jg0_drfeas}
BUF=${BUF:-runs/crl/adapt_11_2_warm2}
ROOT=${ROOT:-runs/crl/adapt_11_3}
TARGETS_FILE=${TARGETS_FILE:-runs/crl/adapt_11_2_many/targets_id50.json}
TARGETS=(${TARGETS:-id000 id001 id002 id003 id004 id005})
SEEDS=(${SEEDS:-0 1})
ARMS=(${ARMS:-baseline ctx_critic ctx_actor_critic})
CRITICS=(${CRITICS:-existing fresh})
GPUS=(${GPUS:-0 1 2 3})
SCALE=${SCALE:-0.15}
LAUNCHES=${LAUNCHES:-10}
WORKERS=${WORKERS:-5}
TRIES=${TRIES:-3}
EXTRA=${EXTRA:-}
PY=.venv-jax/bin/python
mkdir -p "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
unset VIRTUAL_ENV PYTHONPATH

run_one() {  # gpu critic name
  local gpu=$1 critic=$2 name=$3 out=$ROOT/$2/$3 try
  mkdir -p "$out"
  for try in $(seq 1 "$TRIES"); do
    if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$critic/$name] done $(date +%H:%M)"; return 0; fi
    CUDA_VISIBLE_DEVICES=$gpu $PY -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run "$SRC/$name" --out "$out" \
      --targets-file "$TARGETS_FILE" --targets "${TARGETS[@]}" --conditions append_target --matched-control \
      --final-eval-only --launches "$LAUNCHES" --env-workers "$WORKERS" --residual-scale "$SCALE" --critic "$critic" \
      --load-replay "$BUF/$name/warm_replay.npz" $EXTRA >> "$out/stdout.log" 2>&1
    rc=$?
    if grep -q '"all_done": true' "$out/adapt.log" 2>/dev/null; then echo "[$critic/$name] done $(date +%H:%M)"; return 0; fi
    echo "[$critic/$name] attempt $try exited with $rc at $(date +%H:%M); see $out/stdout.log"
    sleep 30
  done
  echo "[$critic/$name] FAILED after $TRIES attempts"
  return 1
}

echo "launching on $(hostname) at $(date) -> $ROOT (targets ${TARGETS[*]}, critics ${CRITICS[*]}, GPUs ${GPUS[*]})"
pids=(); i=0
if [ -n "${JOBS:-}" ]; then  # explicit placement: JOBS="gpu:critic:arm_sSEED ..." (one host's share)
  for j in $JOBS; do
    IFS=: read -r gpu critic name <<< "$j"
    run_one "$gpu" "$critic" "$name" &
    pids+=($!); sleep 5
  done
  SEEDS=()
fi
for seed in "${SEEDS[@]}"; do
  for arm in "${ARMS[@]}"; do
    for critic in "${CRITICS[@]}"; do
      gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
      run_one "$gpu" "$critic" "${arm}_s$seed" &
      pids+=($!); sleep 5
    done
  done
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
echo "all done at $(date) (failures: $fail)"
exit $fail
