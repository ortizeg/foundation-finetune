#!/usr/bin/env bash
# Local side of a round-2 YOLOE arm, once /workspace/finish.log on its box says FINISHED:
# scp the dumps back, score, write meta.json, destroy the box.
#
#   models/yoloe/finish_r2_local.sh <label-suffix> <arm>
#   models/yoloe/finish_r2_local.sh full_640_frac25_d0 yoloe_full_640_frac25_d0
set -euo pipefail
SUF=$1; ARM=$2
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/vast/instances/ffm-yoloe-r2-$SUF.env"
SSHO=(-o StrictHostKeyChecking=no -o ServerAliveInterval=30)
ssh -i "$SSH_KEY" "${SSHO[@]}" -p "$SSH_PORT" "root@$SSH_HOST" "grep -q 'FINISHED $ARM' /workspace/finish.log" \
  || { echo "not finished: $ARM"; exit 1; }
OUT="$REPO/results/yoloe/$ARM"
mkdir -p "$OUT"
scp -i "$SSH_KEY" "${SSHO[@]}" -P "$SSH_PORT" "root@$SSH_HOST:/workspace/out/$ARM/*" "$OUT/"
tail -n 60 "$OUT/train.log" > "$OUT/train.log.tail" && mv "$OUT/train.log.tail" "$OUT/train.log"
for s in valid test; do "$REPO/common/score.sh" "$OUT/$s.json" $s "$OUT/${s}_metrics.json"; done
DPH=$(vastai show instance "$INSTANCE_ID" --raw | python3 -c "import json,sys;print(json.load(sys.stdin)['dph_total'])")
python3 "$REPO/models/yoloe/make_meta.py" "$OUT" "$DPH" "RTX 4090 (vast.ai)" --note "Round 2, seed 0. imgsz 640, batch 16."
vastai destroy instance "$INSTANCE_ID" -y >/dev/null 2>&1 || echo y | vastai destroy instance "$INSTANCE_ID"
echo "done $ARM (destroyed $INSTANCE_ID)"
