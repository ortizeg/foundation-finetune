#!/usr/bin/env bash
# Local: every 2 min, harvest (fetch + score + destroy) every ffm-yolox-<prefix>* box whose finish.log
# says FINISHED; report TRAIN/SETUP FAILED boxes once (left up for inspection). Exits when no box is left.
#   bash models/yolox/gap/autoharvest.sh gap_
set -uo pipefail
P=${1:?label prefix after ffm-yolox-}
HERE="$(cd "$(dirname "$0")/../../.." && pwd)"
DONE=" "
while true; do
  live=0
  for f in "$HERE"/vast/instances/ffm-yolox-${P}*.env; do
    [ -f "$f" ] || continue
    L=$(basename "$f" .env); ARM=${L#ffm-yolox-}
    case "$DONE" in *" $L "*) continue ;; esac
    live=$((live+1))
    source "$f"
    st=$(ssh -n -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10 -p "$SSH_PORT" "root@$SSH_HOST" \
      'grep -aE "^(FINISHED|TRAIN FAILED|SETUP FAILED)" /workspace/finish.log 2>/dev/null | tail -1' 2>/dev/null)
    case "$st" in
      FINISHED*) if bash "$HERE/models/yolox/harvest.sh" "$L" "$ARM" > "$HERE/results/yolox/_gap/launch/harvest_$ARM.log" 2>&1; then
                   DONE="$DONE$L "; mv "$f" "$HERE/vast/instances/_old_yolox/" 2>/dev/null; echo "HARVESTED $ARM $(grep -o '"mAP_50_95": [0-9.]*' "$HERE/results/yolox/$ARM/valid_metrics.json" | head -1)"
                 else echo "HARVEST ERROR $ARM"; fi ;;
      *FAILED*) DONE="$DONE$L "; echo "FAILED $ARM: $st (box left up)" ;;
    esac
  done
  [ "$live" -eq 0 ] && { echo "ALL DONE"; break; }
  sleep 120
done
