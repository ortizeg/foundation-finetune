#!/usr/bin/env bash
# Local: one status line per yolo26m r2 box (epoch rows done, finish.log tail).
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
for f in "$HERE"/vast/instances/ffm-yolo26m-r2-*.env; do
  source "$f"; L=$(basename "$f" .env)
  out=$(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=15 -o BatchMode=yes -p "$SSH_PORT" "root@$SSH_HOST" \
    'for r in /workspace/runs/*/results.csv; do [ -f "$r" ] && echo -n "$(basename $(dirname $r)) ep=$(($(wc -l < $r)-1)) best=$(tail -n +2 $r | cut -d, -f9 | sort -g | tail -1) "; done; tail -n 1 /workspace/finish.log 2>/dev/null | cut -c1-80; tail -c 200 /workspace/*.log 2>/dev/null | grep -aoE "Error[^ ]*|Traceback|CUDA out of memory" | sort -u | tr "\n" " "' 2>/dev/null)
  echo "$L $INSTANCE_ID | $out"
done
