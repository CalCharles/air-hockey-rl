#!/usr/bin/env bash
# Source-sim reference: before-eval of each pretrained run on 34 of its own training environments (+ target id000
# as a reproducibility check), GPUs 0 and 1, same eval as the many-target "before".
cd /data/rohanp/air-hockey-rl
R=runs/crl/adapt_11_2_many/source_train_envs
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 TF_CPP_MIN_LOG_LEVEL=2 XLA_FLAGS=--xla_gpu_autotune_level=2
unset VIRTUAL_ENV PYTHONPATH
i=0; pids=()
for s in 0 1 2; do for arm in baseline oracle_actor_critic ctx_critic ctx_actor_critic; do
  n=${arm}_s$s; gpu=$((i % 2)); i=$((i + 1)); mkdir -p $R/$n
  ( CUDA_VISIBLE_DEVICES=$gpu .venv-jax/bin/python -m scripts.goal_conditioned_rl.adapt_warm_jg0_dr \
      --run runs/crl/jg0_drfeas/$n --out $R/$n --targets-file $R/${n}_evallist.json --all-targets --eval-only \
      --launches 10 --env-workers 4 > $R/$n/stdout.log 2>&1; echo "[$n] exit $? $(date +%H:%M)" ) &
  pids+=($!); sleep 3
done; done
wait; echo "all done $(date)"
