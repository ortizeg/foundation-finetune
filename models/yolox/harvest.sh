#!/usr/bin/env bash
# Local: fetch + score one finished arm, record box cost info, then destroy the box.
#   models/yolox/harvest.sh <label> <arm> [ckpt]
set -euo pipefail
LABEL=$1; ARM=$2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
"$HERE/models/yolox/fetch_arm.sh" "$LABEL" "$ARM" ${3:-} 2>&1 | grep -v -E "Welcome|Have fun"
D="$HERE/results/yolox/$ARM"
[ -s "$D/valid_metrics.json" ] || { echo "NO VALID METRICS for $ARM; not destroying"; exit 1; }
vastai show instance "$INSTANCE_ID" --raw | python3 -c "
import json,sys,time
i=json.load(sys.stdin)
print(json.dumps({'instance_id':i['id'],'label':i.get('label'),'gpu':i['gpu_name'],'gpu_ram_mb':i['gpu_ram'],'dph':i['dph_total'],
 'start':i['start_date'],'end':time.time(),'box_hours':round((time.time()-i['start_date'])/3600,3),
 'cost_usd':round((time.time()-i['start_date'])/3600*i['dph_total'],3)}))" > "$D/box.json"
cat "$D/box.json"
vastai destroy instance "$INSTANCE_ID" -y >/dev/null 2>&1 || echo y | vastai destroy instance "$INSTANCE_ID" >/dev/null
echo "destroyed $INSTANCE_ID"
