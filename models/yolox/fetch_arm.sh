#!/usr/bin/env bash
# Local: pull one finished YOLOX arm from its box and score it.
#   models/yolox/fetch_arm.sh <label> <arm> [ckpt]   (ckpt: also copy best_ckpt.pth + ONNX to results/yolox/_ckpt)
set -euo pipefail
LABEL=$1; ARM=$2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
D="$HERE/results/yolox/$ARM"; mkdir -p "$D"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -p "$SSH_PORT" "root@$SSH_HOST")
for f in valid.json test.json train_log.txt train_time_$ARM.txt sha256.txt; do
  "${SSH[@]}" "cat /workspace/out/$ARM/$f" > "$D/$f" 2>/dev/null || rm -f "$D/$f"
done
"${SSH[@]}" "cat /workspace/finish.log" > "$D/finish.log"
"${SSH[@]}" "cd /workspace/YOLOX && python3 -c \"import torch,json;s=torch.load('/workspace/out/$ARM/best_ckpt.pth',map_location='cpu',weights_only=False);print(json.dumps({'start_epoch':s['start_epoch'],'best_ap':float(s['best_ap'])}))\"; nvidia-smi --query-gpu=name --format=csv,noheader" > "$D/ckpt_info.txt"
if [ "${3:-}" = ckpt ]; then
  mkdir -p "$HERE/results/yolox/_ckpt"
  "${SSH[@]}" "cat /workspace/out/$ARM/best_ckpt.pth" > "$HERE/results/yolox/_ckpt/$ARM.pth"
  "${SSH[@]}" "ls /workspace/out/$ARM/*.onnx" 2>/dev/null | while read -r o; do "${SSH[@]}" "cat $o" > "$HERE/results/yolox/_ckpt/$(basename "$o")"; done
fi
for sp in valid test; do [ -s "$D/$sp.json" ] && "$HERE/common/score.sh" "$D/$sp.json" $sp "$D/${sp}_metrics.json"; done
cat "$D/ckpt_info.txt"
