#!/usr/bin/env bash
# Local: one status line per ffm-yolox box (finish.log tail, last train line, GPU mem/util).
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
for f in "$HERE"/vast/instances/ffm-yolox-*.env; do
  source "$f"; L=$(basename "$f" .env)
  out=$(ssh -n -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 -o BatchMode=yes -p "$SSH_PORT" "root@$SSH_HOST" \
    'tail -n1 /workspace/finish.log 2>/dev/null | cut -c1-60; grep -ao "epoch: [0-9]*/[0-9]*, iter: [0-9]*/[0-9]*" /workspace/train_*.log 2>/dev/null | tail -1; grep -a "Average Precision  (AP) @\[ IoU=0.50:0.95 | area=   all" /workspace/train_*.log 2>/dev/null | tail -1 | grep -oE "[0-9.]+$"; grep -alE "Traceback|out of memory" /workspace/train_*.log /workspace/setup.log 2>/dev/null; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader' 2>/dev/null | tr '\n' ' ')
  echo "$L $INSTANCE_ID | $out"
done
