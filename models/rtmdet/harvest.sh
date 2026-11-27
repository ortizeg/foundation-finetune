#!/usr/bin/env bash
# Local: fetch + score one finished RTMDet arm, record box cost, destroy the box.
#   models/rtmdet/harvest.sh <label> <arm>
set -euo pipefail
LABEL=$1; ARM=$2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
"$HERE/models/rtmdet/fetch_arm.sh" "$LABEL" "$ARM" 2>&1 | grep -v -E "Welcome|Have fun"
D="$HERE/results/rtmdet/$ARM"
[ -s "$D/valid_metrics.json" ] || { echo "NO VALID METRICS for $ARM; not destroying"; exit 1; }
# HF private storage is full: keep the checkpoint locally; never destroy without it
C="$HERE/results/rtmdet/_ckpt/$ARM.pth"; mkdir -p "$(dirname "$C")"
[ "$(stat -f%z "$C" 2>/dev/null || echo 0)" -gt 100000000 ] || scp -q -o ConnectTimeout=15 -o ServerAliveInterval=15 \
  -i "$SSH_KEY" -P "$SSH_PORT" "root@$SSH_HOST:/workspace/out/$ARM/best_*.pth" "$C"
[ "$(stat -f%z "$C" 2>/dev/null || echo 0)" -gt 100000000 ] || { echo "NO CHECKPOINT for $ARM; not destroying"; exit 1; }
vastai show instance "$INSTANCE_ID" --raw | python3 -c "
import json,sys,time
i=json.load(sys.stdin)
print(json.dumps({'instance_id':i['id'],'label':i.get('label'),'gpu':i['gpu_name'],'gpu_ram_mb':i['gpu_ram'],'dph':i['dph_total'],
 'start':i['start_date'],'end':time.time(),'box_hours':round((time.time()-i['start_date'])/3600,3),
 'cost_usd':round((time.time()-i['start_date'])/3600*i['dph_total'],3)}))" > "$D/box.json"
cat "$D/box.json"
vastai destroy instance "$INSTANCE_ID" -y >/dev/null 2>&1 || echo y | vastai destroy instance "$INSTANCE_ID" >/dev/null
echo "destroyed $INSTANCE_ID"
