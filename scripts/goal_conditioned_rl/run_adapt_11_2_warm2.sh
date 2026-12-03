#!/usr/bin/env bash
# Spec 11.2 warm-replay redo with a saved, sanity-checked warm buffer (adapt_warm_jg0_dr.py), spread over GPUs
# (round-robin, no MPS). 4 arms x 3 seeds, encoder trained (no frozen-encoder copies).
#
#   Stage 1 (buffer check): frozen-policy fill of the 1M replay -> <out>/warm_replay.npz; the checkpoint on
#            pretraining's own eval (val_id + test_id, full 5x7 lattice) and on the targets; then 20k transitions /
#            2000 updates on the source sims (box-A DR, uniform goals = append_dr), with pretraining's eval after
#            every chunk (test_id at the end).
#   Stage 2 (adaptation): mix / append_target / fresh on target0-3 from the saved buffer; specialists' ceiling.
#
#     scripts/goal_conditioned_rl/run_adapt_11_2_warm2.sh            # both stages
#     STAGES=1 GPUS="0 1 2 3" ROOT=runs/crl/adapt_11_2_warm2 scripts/goal_conditioned_rl/run_adapt_11_2_warm2.sh
# Summaries: scripts/goal_conditioned_rl/summarize_adapt_11_2_warm2.py --root $ROOT (buffer check)
#            scripts/goal_conditioned_rl/summarize_adapt_11_2_warm.py --root $ROOT (adaptation, 12-01 format)
set -euo pipefail
cd "$(dirname "$0")/../.."
SRC=${SRC:-runs/crl/jg0_drfeas}
SPEC=${SPEC:-runs/crl/specialists}
ROOT=${ROOT:-runs/crl/adapt_11_2_warm2}
SEEDS=(${SEEDS:-0 1 2})
ARMS=(${ARMS:-baseline oracle_actor_critic ctx_critic ctx_actor_critic})
GPUS=(${GPUS:-0 1 2 3})
STAGES=(${STAGES:-1 2})
TARGETS=(${TARGETS:-target0 target1 target2 target3})
WORKERS=${WORKERS:-5}
PY=.venv-jax/bin/python
mkdir -p "$ROOT"
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2
unset VIRTUAL_ENV PYTHONPATH

run_one() {  # gpu log name src extra args...
  local gpu=$1 logname=$2 name=$3 src=$4; shift 4
  local out=$ROOT/$name
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=$gpu $PY -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr --run "$src" --out "$out" \
    --env-workers "$WORKERS" --fill-workers "$WORKERS" "$@" > "$out/$logname" 2>&1 \
    || { echo "[$name] $logname FAILED, see $out/$logname"; return 1; }
  echo "[$name] $logname done $(date +%H:%M)"
}

echo "launching on $(hostname) at $(date) -> $ROOT (GPUs ${GPUS[*]}, stages ${STAGES[*]})"
fail=0
for stage in "${STAGES[@]}"; do
  pids=(); i=0
  for seed in "${SEEDS[@]}"; do
    for arm in "${ARMS[@]}"; do
      gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
      name=${arm}_s$seed
      if [ "$stage" = 1 ]; then
        run_one "$gpu" stage1.log "$name" "$SRC/$name" --targets "${TARGETS[@]}" --conditions append_dr \
          --save-replay --pretrain-eval &
      else
        run_one "$gpu" stage2.log "$name" "$SRC/$name" --targets "${TARGETS[@]}" \
          --conditions mix append_target fresh --load-replay "$ROOT/$name/warm_replay.npz" &
      fi
      pids+=($!); sleep 5
    done
  done
  if [ "$stage" = 2 ]; then  # specialists: before-eval only, on their own target (the ceiling)
    for t in "${TARGETS[@]}"; do
      gpu=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
      run_one "$gpu" stage2.log "specialist_$t" "$SPEC/${t}_s0" --targets "$t" --eval-only &
      pids+=($!)
    done
  fi
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  echo "stage $stage done at $(date) (failures so far: $fail)"
  [ "$fail" = 0 ] || exit 1
done
$PY -m scripts.goal_conditioned_rl.summarize_adapt_11_2_warm --root "$ROOT" || true
exit $fail
