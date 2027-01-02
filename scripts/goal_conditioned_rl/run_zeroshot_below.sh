#!/usr/bin/env bash
# Zero-shot below-table goals (2027-01-01). Configs: configs/crl/zeroshot_below/{base,upper,below}.yaml.
#   train:  5 seeds x {upper, below} specialists in the clean s1_id_0 env, one per GPU over p1/p2/p3.
#   eval:   per seed, on the below-region eval items (64 env copies x 35 fixed goals, own launch seed each):
#             zs       upper best_policy commanded the below goal        (zero-shot)
#             cmdup    upper best_policy commanded an upper goal          (goal-ignoring floor)
#             zero     action 0 throughout                                (do-nothing floor, seed 0 only)
#           the ceiling (below best_policy) and the in-region reference (upper best_policy on upper goals)
#           come from each training run's own final_eval.json.
# Runs live on each host's local disk, /var/local/rohanp/crl_zeroshot/runs/<name>; `collect` rsyncs them to p1.
# Usage: [CFG=... ROOT=... CKPTS="best_policy final_policy"] run_zeroshot_below.sh train | eval | collect
set -euo pipefail
REPO=/u/rohanp/air-hockey-rl
PY=/var/local/rohanp/envs/.venv-jax/bin/python
ROOT=${ROOT:-/var/local/rohanp/crl_zeroshot/runs}
CFG=${CFG:-configs/crl/zeroshot_below}     # 25M rerun: CFG=configs/crl/zeroshot_below_25m ROOT=.../runs_25m
CKPTS=${CKPTS:-best_policy}                 # eval: which upper checkpoints to evaluate (space-separated)
# name host gpu
TRAIN=(
  "upper_s0 p1 0" "upper_s1 p1 1" "below_s0 p1 2" "below_s1 p1 3"
  "upper_s2 p2 0" "below_s2 p2 1" "upper_s3 p2 2"
  "below_s3 p3 0" "upper_s4 p3 1" "below_s4 p3 2"
)

launch() {  # host gpu run_dir config seed [--set ...]
  local host=$1 gpu=$2 rd=$3 cfg=$4 seed=$5; shift 5
  ssh -o BatchMode=yes "$host" "mkdir -p $rd && cd $REPO && CUDA_VISIBLE_DEVICES=$gpu nohup $PY -m \
    scripts.goal_conditioned_rl.train_jg0_dr --config $cfg --seed $seed --run-dir $rd $* \
    > $rd/stdout.log 2>&1 < /dev/null & echo \"$host gpu$gpu pid \$! -> $rd\""
}

case "${1:-}" in
  train)
    for j in "${TRAIN[@]}"; do
      read -r name host gpu <<< "$j"
      region=${name%_s*}; seed=${name##*_s}
      launch "$host" "$gpu" "$ROOT/$name" "$CFG/$region.yaml" "$seed"
    done ;;
  eval)  # run on the host that trained upper_s<seed>, same GPU (free by then)
    for j in "${TRAIN[@]}"; do
      read -r name host gpu <<< "$j"
      [[ $name == upper_* ]] || continue
      seed=${name##*_s}
      for ck in $CKPTS; do
        sfx=$([[ $ck == best_policy ]] && echo "" || echo "_${ck%_policy}")
        pol=$ROOT/$name/$ck.msgpack
        launch "$host" "$gpu" "$ROOT/eval_zs${sfx}_s$seed" "$CFG/below.yaml" "$seed" \
          --set total_steps=0 init_policy=$pol
        launch "$host" "$gpu" "$ROOT/eval_cmdup${sfx}_s$seed" "$CFG/below.yaml" "$seed" \
          --set total_steps=0 init_policy=$pol eval_command_region=upper
      done
      if [[ $seed == 0 ]]; then
        launch "$host" "$gpu" "$ROOT/eval_zero" "$CFG/below.yaml" 0 \
          --set total_steps=0 init_policy=$ROOT/$name/best_policy.msgpack eval_policy=zero
      fi
    done ;;
  collect)
    for h in p2 p3; do rsync -a "$h:$ROOT/" "$ROOT/"; done ;;
  *) echo "usage: $0 train|eval|collect" >&2; exit 2 ;;
esac
