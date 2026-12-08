#!/usr/bin/env bash
# SimDist step 3: online adaptation in the target sim, then a re-evaluation of the adapted MPPI agent
# (foreground; meant for tmux). Only the world model's dynamics transformer is finetuned.
#   round 0          collect EPISODES MPPI episodes with the pretrained model (zero-shot)
#   rounds 1..ROUNDS finetune on all target episodes so far, then collect EPISODES more with the new model
# -> ROUNDS finetunes, (ROUNDS + 1) * EPISODES target episodes; the final model is wm_round$ROUNDS.pt.
# The evaluation then uses the tables' protocol (16 episodes, 5000-step cap, episode seeds 300000-300015;
# adaptation episodes use seeds 700000+, so they never overlap) and prints it next to the zero-shot MPPI.
#
#   bash scripts/simdist/run_adapt.sh
#   GPU=1 ENV=target OUT=runs/simdist/clean_to_hist4/adapt_hl4 bash scripts/simdist/run_adapt.sh   # hist_len 4 target
set -euo pipefail
cd "$(dirname "$0")/../.."

ROOT=${ROOT:-runs/simdist/clean_to_hist4}
WM=${WM:-$ROOT/wm/best.pt}
ENV=${ENV:-configs/new_juggle/sysid_v2_hist2.yaml}  # target sim with hist_len 2 ("target" = the hist_len 4 original)
OUT=${OUT:-$ROOT/adapt_hl2}
GPU=${GPU:-0}
ROUNDS=${ROUNDS:-4}
EPISODES=${EPISODES:-16}   # online MPPI episodes collected per round
HORIZON=${HORIZON:-5000}
PY=.venv/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/airhockey-mpl
log() { echo "[$(date '+%F %T')] $*"; }
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

log "adapting $WM in $ENV: $ROUNDS rounds x $EPISODES episodes, cap $HORIZON, GPU $GPU -> $OUT"
if [[ ! -f "$OUT/wm_round$ROUNDS.pt" ]]; then
    $PY -m scripts.simdist.adapt_online --wm "$WM" --env "$ENV" --out "$OUT" --rounds "$ROUNDS" \
        --episodes-per-round "$EPISODES" --horizon "$HORIZON" --device "cuda:$GPU"
fi

EVAL="--env $ENV --episodes 16 --horizon $HORIZON --seed-base 300000 --device cuda:$GPU"
log "evaluating the adapted model (wm_round$ROUNDS.pt) and the zero-shot model"
[[ -f "$OUT/eval_adapted/results.json" ]] || \
    $PY -m scripts.simdist.evaluate --agent mppi --wm "$OUT/wm_round$ROUNDS.pt" $EVAL --out "$OUT/eval_adapted"
[[ -f "$OUT/eval_zeroshot/results.json" ]] || \
    $PY -m scripts.simdist.evaluate --agent mppi --wm "$WM" $EVAL --out "$OUT/eval_zeroshot"

$PY - "$OUT" <<'EOF'
import json, sys
import numpy as np
out = sys.argv[1]
print("\n| MPPI | Steps | Return | Juggles | Reached cap |\n|---|---|---|---|---|")
for name, sub in (("Zero-shot (pretrained)", "eval_zeroshot"), ("Adapted (final round)", "eval_adapted")):
    eps = json.load(open(f"{out}/{sub}/results.json"))["episodes"]
    cells = []
    for k in ("steps", "return", "juggles", "reached_horizon"):
        x = np.array([float(e[k]) for e in eps])
        m, se = x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        cells.append(f"{int(x.sum())}/{len(x)} = {m:.0%} ± {se:.0%}" if k == "reached_horizon" else f"{m:.1f} ± {se:.1f}")
    print(f"| {name} | " + " | ".join(cells) + " |")
print(f"\n16 episodes, mean ± SE. Per-round online results: {out}/log.json")
EOF
log "done"
