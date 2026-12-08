#!/usr/bin/env bash
# SimDist pipeline, clean sustained-juggling sim (source) -> original sysid-v2 hist4 sim (target).
# See notes/docs/training/simdist.md. Stages (STAGE=<name> starts there, each stage skips work
# whose output already exists):
#   td3      TD3 experts in the clean sim (the clean_upper / gamma 0.995 / 1M-step recipe of
#            run_clean_juggle_seeds.sh), all seeds at once, alternating GPUS; waits for them
#   select   evaluate each expert in the source sim, keep the longest-surviving one
#   data     SimDist pretraining data from that expert (4M steps)
#   wm       pretrain the world model (100k updates)
#   zeroshot expert / world-model policy / MPPI, each in the source and the target sim
# The online adaptation in the target is a separate command (scripts.simdist.adapt_online), printed at the end.
#
#   GPUS="0 1" bash scripts/simdist/run_pipeline.sh                 # everything
#   EXPERT=runs/td3/clean_juggle_g0995/seed4 STAGE=data GPUS="2 3" ROOT=runs/simdist/existing_seed4 \
#       bash scripts/simdist/run_pipeline.sh                        # reuse an existing expert
set -euo pipefail
cd "$(dirname "$0")/../.."

ROOT=${ROOT:-runs/simdist/clean_to_hist4}
read -r -a SEED_LIST <<< "${SEEDS:-0 1 2 3}"
read -r -a GPU_LIST <<< "${GPUS:-0 1}"
STAGE=${STAGE:-td3}
DATA_STEPS=${DATA_STEPS:-4000000}
WM_STEPS=${WM_STEPS:-100000}
WORKERS=${WORKERS:-48}
PY=.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/airhockey-mpl
GPU0=${GPU_LIST[0]}
mkdir -p "$ROOT"
stages=(td3 select data wm zeroshot)
start=-1
for i in "${!stages[@]}"; do [[ ${stages[$i]} == "$STAGE" ]] && start=$i; done
(( start >= 0 )) || { echo "unknown STAGE=$STAGE (one of ${stages[*]})"; exit 1; }
run() { local i; for i in "${!stages[@]}"; do [[ ${stages[$i]} == "$1" ]] && (( i >= start )) && return 0; done; return 1; }
log() { echo "[$(date '+%F %T')] $*"; }

if run td3; then
    pids=()
    for i in "${!SEED_LIST[@]}"; do
        seed=${SEED_LIST[$i]}
        gpu=${GPU_LIST[$((i % ${#GPU_LIST[@]}))]}
        dir="$ROOT/td3/seed$seed"
        if [[ -f "$dir/model.pth" && -d "$dir/checkpoint_1000000" ]]; then log "td3 seed $seed done already"; continue; fi
        mkdir -p "$ROOT/td3"  # not $dir: td3_training moves to <dir>r1 if it exists
        log "td3 seed $seed on GPU $gpu -> $dir (log $ROOT/td3/seed$seed.log)"
        CUDA_VISIBLE_DEVICES=$gpu $PY -u -m scripts.td3.td3_training \
            --args-file configs/td3/sustained/clean_upper.yaml \
            --total-timesteps 1000000 --gamma 0.995 --seed "$seed" \
            --run-name "simdist_expert_seed$seed" --log-parent-dir "$dir" > "$ROOT/td3/seed$seed.log" 2>&1 &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid" || { log "a TD3 run failed (see $ROOT/td3/*.log)"; exit 1; }; done
fi

if run select && [[ -z "${EXPERT:-}" ]]; then
    best="" best_steps=-1
    for seed in "${SEED_LIST[@]}"; do
        run_dir="$ROOT/td3/seed$seed"
        out="$ROOT/select/seed$seed"
        [[ -f "$out/results.json" ]] || $PY -m scripts.simdist.evaluate --agent expert --expert "$run_dir" \
            --env source --episodes 16 --horizon 5000 --seed-base 300000 --device cpu --out "$out"
        steps=$($PY -c "import json;print(json.load(open('$out/results.json'))['summary']['steps'][0])")
        log "seed $seed ($run_dir): mean source survival $steps / 5000"
        if $PY -c "import sys; sys.exit(0 if $steps > $best_steps else 1)"; then best=$run_dir best_steps=$steps; fi
    done
    echo "$best" > "$ROOT/expert.txt"
fi
EXPERT=${EXPERT:-$(cat "$ROOT/expert.txt")}
log "expert: $EXPERT"

DATA="$ROOT/data/pretrain.npz"
WM="$ROOT/wm/best.pt"
if run data && [[ ! -f $DATA ]]; then
    $PY -m scripts.simdist.generate_data --expert "$EXPERT" --steps "$DATA_STEPS" --workers "$WORKERS" --out "$DATA"
fi
if run wm && [[ ! -f "$ROOT/wm/last.pt" ]]; then
    $PY -m scripts.simdist.train_world_model --data "$DATA" --out "$ROOT/wm" --steps "$WM_STEPS" --device "cuda:$GPU0"
fi
if run zeroshot; then
    for env in source target; do
        [[ -f "$ROOT/zeroshot/expert_$env/results.json" ]] || $PY -m scripts.simdist.evaluate --agent expert \
            --expert "$EXPERT" --env $env --episodes 20 --horizon 2000 --device cpu --out "$ROOT/zeroshot/expert_$env"
        for agent in wm_policy mppi; do
            [[ -f "$ROOT/zeroshot/${agent}_$env/results.json" ]] || $PY -m scripts.simdist.evaluate --agent $agent \
                --wm "$WM" --env $env --episodes 20 --horizon 2000 --device "cuda:$GPU0" --out "$ROOT/zeroshot/${agent}_$env"
        done
    done
    cat "$ROOT"/zeroshot/*/summary.md
fi
log "next: online adaptation in the target sim:"
echo "  $PY -m scripts.simdist.adapt_online --wm $WM --out $ROOT/adapt --device cuda:$GPU0"
