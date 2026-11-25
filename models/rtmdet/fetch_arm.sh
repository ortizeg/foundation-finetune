#!/usr/bin/env bash
# Local: pull one finished RTMDet arm from its box and score its native dumps.
#   models/rtmdet/fetch_arm.sh <label> <arm>
set -euo pipefail
LABEL=$1; ARM=$2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
D="$HERE/results/rtmdet/$ARM"; R="$HERE/results/rtmdet/_raw"; mkdir -p "$D" "$R"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -p "$SSH_PORT" "root@$SSH_HOST")
for f in valid.json test.json train_log.txt train_time_$ARM.txt sha256.txt $ARM.py; do
  "${SSH[@]}" "cat /workspace/out/$ARM/$f" > "$D/$f" 2>/dev/null || rm -f "$D/$f"
done
for sp in valid test; do "${SSH[@]}" "cat /workspace/out/$ARM/${sp}_raw.npz" > "$R/${ARM}_$sp.npz" 2>/dev/null || rm -f "$R/${ARM}_$sp.npz"; done
"${SSH[@]}" "cat /workspace/finish.log" > "$D/finish.log"
"${SSH[@]}" "ls /workspace/out/$ARM/*.pth; grep -a 'Saving checkpoint\|best checkpoint' /workspace/train_$ARM.log | tail -2; grep -a 'coco/bbox_mAP' /workspace/train_$ARM.log | tail -1; nvidia-smi --query-gpu=name --format=csv,noheader" > "$D/ckpt_info.txt"
for sp in valid test; do [ -s "$D/$sp.json" ] && "$HERE/common/score.sh" "$D/$sp.json" $sp "$D/${sp}_metrics.json"; done
cat "$D/ckpt_info.txt"
