#!/bin/bash
# FB training array for the UT mll/ents A40 cluster (slurm-node-001..011).
# Each array task gets one GPU and runs RUNS_PER_JOB lines of TASK_FILE concurrently
# (one full training command per line). Prepared and submitted by
# scripts/fb/ut_slurm/prepare.py; see notes/docs/training/fb-ut-slurm.md.
# Resource lines are defaults sized from the 2026-11-27 pilot; prepare.py passes the
# values it uses on the sbatch command line, which override these.
#SBATCH --job-name=fb
#SBATCH --partition=allnodes
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3-00:00:00

set -u
: "${TASK_FILE:?set TASK_FILE}" "${LOG_DIR:?set LOG_DIR}" "${REPO:?set REPO}"
[ -r "$TASK_FILE" ] || { echo "TASK_FILE $TASK_FILE not readable on $(hostname)" >&2; exit 2; }
mkdir -p "$LOG_DIR" || exit 2
RUNS_PER_JOB=${RUNS_PER_JOB:-2}

echo "node=$(hostname) job=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} gpu=${CUDA_VISIBLE_DEVICES:-none} start=$(date -Is)"
cd "$REPO" || exit 2
# Every FB process uses one torch/BLAS thread (torch_threads: 1 in the configs).
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR=/tmp/${USER}_mpl_${SLURM_JOB_ID}
mkdir -p "$MPLCONFIGDIR"

N=$(wc -l < "$TASK_FILE")
pids=(); logs=()
for slot in $(seq 0 $(( RUNS_PER_JOB - 1 ))); do
  i=$(( SLURM_ARRAY_TASK_ID * RUNS_PER_JOB + slot ))
  [ "$i" -lt "$N" ] || continue
  cmd=$(sed -n "$(( i + 1 ))p" "$TASK_FILE")
  log=$LOG_DIR/run_$(printf '%02d' "$i")_${SLURM_JOB_ID}.log
  echo "run $i -> $log : $cmd"
  # exec: the background PID is the trainer itself, so the forwarded SIGTERM reaches
  # Python (which saves a checkpoint), not a wrapper shell that would die first.
  bash -c "exec $cmd" > "$log" 2>&1 &
  pids+=($!); logs+=("$log")
done
# Forward scancel / time-limit SIGTERM to the trainers so they save a checkpoint.
# Pause running jobs with `scancel --signal=TERM --batch <jobid>` (signal the batch
# shell only; it forwards to the trainers and waits for their saves).
trap 'kill -TERM "${pids[@]}" 2>/dev/null' TERM INT
rc=0
for k in "${!pids[@]}"; do
  p=${pids[$k]}
  wait "$p"; r=$?
  # wait returns >128 if interrupted by the trap; wait again for the real exit.
  while [ $r -gt 128 ] && kill -0 "$p" 2>/dev/null; do wait "$p"; r=$?; done
  echo "Run finished exit=$r" >> "${logs[$k]}"
  [ $r -eq 0 ] || rc=1
done
rm -rf "$MPLCONFIGDIR"
echo "end=$(date -Is) exit=$rc"
exit $rc
