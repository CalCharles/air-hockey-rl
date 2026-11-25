#!/bin/bash
# One jg0 ablation (50M steps, seed 0) on one Vista GH200 node, then the 700-episode lattice eval of its best and
# final policies. Submit all of them with scripts/goal_conditioned_rl/slurm/submit_jg0_ablations.sh (which sets the
# job name, time limit and log path per ablation); by hand:
#     sbatch -t 05:00:00 -J jg0_nonoise scripts/goal_conditioned_rl/slurm/jg0_ablation.slurm nonoise
# Arg 1 = ablation name = configs/crl/jg0_ablations_50M/jg0_<name>.yaml. Re-submitting the same ablation resumes from
# its latest checkpoint (replay restarts empty), or only redoes the evals if training already finished.
#SBATCH --partition=gh
#SBATCH --account=ASC26008
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=05:00:00
#SBATCH --job-name=jg0_ablation
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=rpp689@eid.utexas.edu
set -euo pipefail

ABL=${1:?usage: sbatch jg0_ablation.slurm <bs2048|nosmooth|nolatency|nonoise|all4>}
SEED=${SEED:-0}
# smoke-test overrides only (unset in real submissions): TOTAL_STEPS=1000000 RUN_ROOT=<scratch dir>
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../../..}"
CFG=configs/crl/jg0_ablations_50M/jg0_${ABL}.yaml
RUN=${RUN_ROOT:-runs/crl/jg0_ablations_50M}/jg0_${ABL}_s${SEED}
PY=.venv/bin/python
[ -f "$CFG" ] || { echo "no config $CFG"; exit 1; }
mkdir -p "$RUN"

# JAX on one GPU without grabbing 75 % of it up front (the driver and the learner process share the GPU);
# keep caches off $HOME (its quota has been full before).
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
export XDG_CACHE_HOME=/tmp/${USER}_cache MPLCONFIGDIR=/tmp/${USER}_mpl
unset VIRTUAL_ENV PYTHONPATH

echo "job $SLURM_JOB_ID ablation $ABL seed $SEED on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -c "import jax; d = jax.devices(); assert d[0].platform == 'gpu', d; print('jax', jax.__version__, d)"

if grep -q '"done": true' "$RUN/train.log" 2>/dev/null; then
  echo "training already done; only re-running the evals"
else
  RESUME=()
  [ -f "$RUN/latest_state.json" ] && RESUME=(--resume) && echo "resuming from $(cat "$RUN/latest_state.json")"
  $PY -m scripts.goal_conditioned_rl.train_jg0 --config "$CFG" --seed "$SEED" --gpus 0 --run-dir "$RUN" \
    "${RESUME[@]}" ${TOTAL_STEPS:+--total-steps "$TOTAL_STEPS"} >> "$RUN/stdout.log" 2>&1
fi
echo "training finished at $(date): $(tail -1 "$RUN/train.log")"

# Lattice eval, 35 goals x 20 launches = 700 episodes (~20 s each on the GPU), as in the original run's final eval.
# own  = the env this ablation trained in; base = the unchanged new sim + 2-step latency (only for env ablations).
# Run on the GPU (same numbers as the script's CPU default, 2x faster, and no CUDA-plugin error spam).
EVAL_ENV=(env CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda)
FINAL=$(ls "$RUN"/policy_*M.msgpack | sort | tail -1)
ENV_ABLATION=$($PY -c "import yaml; c = yaml.safe_load(open('$CFG')); print(int(bool(c.get('sim_overrides')) or int(c.get('action_latency', 2)) != 2))")
for tag in best final; do
  pol=$([ $tag = best ] && echo "$RUN/best_policy.msgpack" || echo "$FINAL")
  "${EVAL_ENV[@]}" $PY -m scripts.goal_conditioned_rl.eval_jg0_lattice --policy "$pol" --run-config "$CFG" --launches 20 \
    --out "$RUN/eval_${tag}_own.json" > /dev/null
  if [ "$ENV_ABLATION" = 1 ]; then
    "${EVAL_ENV[@]}" $PY -m scripts.goal_conditioned_rl.eval_jg0_lattice --policy "$pol" --launches 20 \
      --out "$RUN/eval_${tag}_base.json" > /dev/null
  fi
done
echo "evals written: $(ls "$RUN"/eval_*.json | xargs -n1 basename | paste -sd' ') at $(date)"
