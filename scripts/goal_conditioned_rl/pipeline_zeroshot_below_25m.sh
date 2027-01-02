#!/usr/bin/env bash
# 25M-step rerun of the zero-shot below-table experiment, end to end (run after `run_zeroshot_below.sh train`):
# wait for the 10 training runs -> zero-shot / floor evals of the upper best AND final checkpoints -> collect to p1
# -> plots -> touch the flag that releases the CVL reproduction's GPU queue. Prints one line per stage.
set -uo pipefail
REPO=/u/rohanp/air-hockey-rl; PY=/var/local/rohanp/envs/.venv-jax/bin/python
export ROOT=/var/local/rohanp/crl_zeroshot/runs_25m CFG=configs/crl/zeroshot_below_25m
PLOTS=/var/local/rohanp/crl_zeroshot/plots_25m
FLAG=/var/local/rohanp/crl_zeroshot/CRL_25M_DONE
TRAIN="upper_s0:p1 upper_s1:p1 below_s0:p1 below_s1:p1 upper_s2:p2 below_s2:p2 upper_s3:p2 below_s3:p3 upper_s4:p3 below_s4:p3"
EVALS="eval_zs_s0:p1 eval_cmdup_s0:p1 eval_zs_final_s0:p1 eval_cmdup_final_s0:p1 eval_zero:p1
       eval_zs_s1:p1 eval_cmdup_s1:p1 eval_zs_final_s1:p1 eval_cmdup_final_s1:p1
       eval_zs_s2:p2 eval_cmdup_s2:p2 eval_zs_final_s2:p2 eval_cmdup_final_s2:p2
       eval_zs_s3:p2 eval_cmdup_s3:p2 eval_zs_final_s3:p2 eval_cmdup_final_s3:p2
       eval_zs_s4:p3 eval_cmdup_s4:p3 eval_zs_final_s4:p3 eval_cmdup_final_s4:p3"
wait_for() {  # list of name:host; returns 1 if any died without final_eval.json
  while true; do
    local pending=0 dead=""
    for j in $1; do
      n=${j%%:*}; h=${j##*:}
      st=$(ssh -o BatchMode=yes -o ConnectTimeout=10 $h "test -f $ROOT/$n/final_eval.json && echo done || (pgrep -f 'run-dir $ROOT/$n( |\$)' >/dev/null && echo run || echo dead)" 2>/dev/null || echo unreachable)
      [[ $st == run || $st == unreachable ]] && pending=1
      [[ $st == dead ]] && dead="$dead $n"
    done
    [[ -n $dead ]] && { echo "DEAD:$dead"; return 1; }
    [[ $pending == 0 ]] && return 0
    sleep 60
  done
}
wait_for "$TRAIN" || exit 1
echo "TRAINING DONE $(date -u +%H:%M)"
cd $REPO && CKPTS="best_policy final_policy" bash scripts/goal_conditioned_rl/run_zeroshot_below.sh eval >/dev/null
sleep 30
wait_for "$EVALS" || exit 1
echo "EVALS DONE $(date -u +%H:%M)"
bash scripts/goal_conditioned_rl/run_zeroshot_below.sh collect
mkdir -p $PLOTS
T="CRL zero-shot to below-table goals, 25M steps, clean s1_id_0"
$PY scripts/goal_conditioned_rl/plot_zeroshot_below.py --root $ROOT --out $PLOTS --ckpt final --title "$T" > $PLOTS/table_final.md
$PY scripts/goal_conditioned_rl/plot_zeroshot_below.py --root $ROOT --out $PLOTS --ckpt best --title "$T" > $PLOTS/table_best.md
$PY scripts/goal_conditioned_rl/plot_zeroshot_below_curves.py $ROOT $PLOTS >/dev/null
$PY scripts/goal_conditioned_rl/plot_zeroshot_below_losses.py $ROOT $PLOTS >/dev/null
touch $FLAG
echo "ALL DONE, flag set $(date -u +%H:%M)"
