#!/usr/bin/env bash
# Local: pull one finished arm's artifacts from its box and score them.
#   models/yolo26m/fetch_arm.sh <label> <arm>
set -euo pipefail
LABEL=$1; ARM=$2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
D="$HERE/results/yolo26m/$ARM"; mkdir -p "$D"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@$SSH_HOST")
for f in valid.json test.json results.csv args.yaml ffm_train_meta.json; do
  "${SSH[@]}" "cat /workspace/runs/$ARM/$f" > "$D/$f" 2>/dev/null || rm -f "$D/$f"
done
"${SSH[@]}" "tail -c 4000 /workspace/$ARM.log" 2>/dev/null | tr '\r' '\n' | tail -40 > "$D/train.log" || true
mkdir -p "$HERE/results/yolo26m/_ckpt"
"${SSH[@]}" "cat /workspace/runs/$ARM/weights/best.pt" > "$HERE/results/yolo26m/_ckpt/$ARM.pt" 2>/dev/null
for sp in valid test; do [ -s "$D/$sp.json" ] && "$HERE/common/score.sh" "$D/$sp.json" $sp "$D/${sp}_metrics.json"; done
ls "$D"
