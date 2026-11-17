#!/usr/bin/env bash
# Score a dump locally with object-detection-eval's scorer.
#   common/score.sh <dump.json> <valid|test> [out_metrics.json]
set -euo pipefail
ODE="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/object-detection-eval_worktrees/foundation-finetune"
PY="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/object-detection-eval/.pixi/envs/default/bin/python"
DATA="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3"
DUMP="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
OUT=()
if [ $# -ge 3 ]; then mkdir -p "$(dirname "$3")"; OUT=(--out "$(cd "$(dirname "$3")" && pwd)/$(basename "$3")"); fi
cd "$ODE" && "$PY" scripts/score_finetune_dump.py --pred "$DUMP" --split "$2" --data-root "$DATA" ${OUT[@]+"${OUT[@]}"} 2>&1 | grep -E "scored|rror"
