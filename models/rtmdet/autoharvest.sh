#!/usr/bin/env bash
# Local: every 2 min, harvest every ffm-rtmdet-<prefix>* box whose finish.log says FINISHED; report FAILED boxes
# once (left up for inspection). Exits when no box is left.   bash models/rtmdet/autoharvest.sh rtm_
set -uo pipefail
P=${1-}  # label prefix after ffm-rtmdet- ("" = every RTMDet-study box)
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
mkdir -p "$HERE/vast/instances/_old_rtmdet" "$HERE/results/rtmdet/_launch"
DONE=" "
while true; do
  live=0
  for f in "$HERE"/vast/instances/ffm-rtmdet-${P}*.env; do
    [ -f "$f" ] || continue
    L=$(basename "$f" .env); ARM=${L#ffm-rtmdet-}
    case "$DONE" in *" $L "*) continue ;; esac
    live=$((live+1))
    source "$f"
    st=$(ssh -n -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10 -p "$SSH_PORT" "root@$SSH_HOST" \
      'grep -aE "^(FINISHED|TRAIN FAILED|SETUP FAILED|CONVERT FAILED)" /workspace/finish.log 2>/dev/null | tail -1; echo OK' 2>/dev/null)
    if [ -z "$st" ]; then  # direct ssh port dead (seen on several hosts): switch the env file to vast's ssh proxy
      px=$(vastai show instance "$INSTANCE_ID" --raw 2>/dev/null | python3 -c "import json,sys;i=json.load(sys.stdin);print(i['ssh_host'],i['ssh_port'])" 2>/dev/null)
      if [ -n "$px" ] && [ "$px" != "$SSH_HOST $SSH_PORT" ]; then
        sed -i '' -e "s/^SSH_HOST=.*/SSH_HOST=${px% *}/" -e "s/^SSH_PORT=.*/SSH_PORT=${px#* }/" "$f"; echo "PROXY $ARM -> $px"; fi
      continue
    fi
    st=$(echo "$st" | grep -v '^OK$')
    case "$st" in
      FINISHED*) if bash "$HERE/models/rtmdet/harvest.sh" "$L" "$ARM" > "$HERE/results/rtmdet/_launch/harvest_$ARM.log" 2>&1; then
                   DONE="$DONE$L "; mv "$f" "$HERE/vast/instances/_old_rtmdet/"; echo "HARVESTED $ARM val $(grep -o '"mAP_50_95": [0-9.]*' "$HERE/results/rtmdet/$ARM/valid_metrics.json" | head -1) test $(grep -o '"mAP_50_95": [0-9.]*' "$HERE/results/rtmdet/$ARM/test_metrics.json" 2>/dev/null | head -1) $(date +%T)"
                 else echo "HARVEST ERROR $ARM"; fi ;;
      *FAILED*) DONE="$DONE$L "; echo "FAILED $ARM: $st (box left up)" ;;
    esac
  done
  [ "$live" -eq 0 ] && { echo "ALL DONE"; break; }
  sleep 120
done
