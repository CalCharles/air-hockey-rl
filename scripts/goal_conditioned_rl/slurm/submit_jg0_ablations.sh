#!/usr/bin/env bash
# Submit the jg0 50M-step ablations, one gh node (one GH200) each:
#     scripts/goal_conditioned_rl/slurm/submit_jg0_ablations.sh                 # all five
#     scripts/goal_conditioned_rl/slurm/submit_jg0_ablations.sh nonoise bs2048  # a subset
#     DRY_RUN=1 scripts/goal_conditioned_rl/slurm/submit_jg0_ablations.sh       # print the sbatch lines only
# Skips an ablation that already has a job queued or running. Logs: runs/crl/jg0_ablations_50M/slurm/<name>-<jobid>.out
# Progress: .venv/bin/python -m scripts.goal_conditioned_rl.summarize_jg0_ablations
#
# Time limits = about 2x the run time measured on a GH200 (smoke tests 2026-11-23, steady state per 500k-step round):
#   batch 256 (nosmooth, nolatency, nonoise):            ~85 s/round x 100 rounds = 2.4 h + ~5 min start/eval -> 5 h
#   bs2048, all4 (2000 updates of 2048):                 ~44 s/round x 100 rounds = 1.2 h + ~5 min           -> 2.5 h
# Short limits backfill sooner on the busy gh queue; a job that does time out resumes when submitted again.
set -euo pipefail
cd "$(dirname "$0")/../../.."
ALL=(bs2048 nosmooth nolatency nonoise all4)
ABLS=("${@:-${ALL[@]}}")
LOGDIR=runs/crl/jg0_ablations_50M/slurm
mkdir -p "$LOGDIR"
for abl in "${ABLS[@]}"; do
  [ -f "configs/crl/jg0_ablations_50M/jg0_${abl}.yaml" ] || { echo "unknown ablation '$abl' (have: ${ALL[*]})"; exit 1; }
  case $abl in bs2048|all4) t=02:30:00 ;; *) t=05:00:00 ;; esac
  name=jg0_$abl
  if squeue -u "$USER" -h -n "$name" -o %i | grep -q .; then
    echo "$name: already queued/running (job $(squeue -u "$USER" -h -n "$name" -o %i | paste -sd,)), skipped"
    continue
  fi
  cmd=(sbatch --parsable -t "$t" -J "$name" -o "$LOGDIR/${abl}-%j.out" scripts/goal_conditioned_rl/slurm/jg0_ablation.slurm "$abl")
  if [ -n "${DRY_RUN:-}" ]; then echo "${cmd[*]}"; else echo "$name: job $("${cmd[@]}") (time $t)"; fi
done
