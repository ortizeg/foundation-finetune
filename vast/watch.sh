#!/usr/bin/env bash
# Per-box health: newest /workspace log, minutes since it changed, its last line, GPU util/mem.
cd "$(dirname "$0")"
for f in instances/*.env; do
  [ -e "$f" ] || continue
  # shellcheck disable=SC1090
  source "$f"; L=$(basename "$f" .env)
  OUT=$(ssh -n -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=8 -o BatchMode=yes -p "$SSH_PORT" "root@$SSH_HOST" '
    LOG=$(ls -t /workspace/*.log /workspace/*/*.log 2>/dev/null | head -1)
    if [ -n "$LOG" ]; then AGE=$(( ($(date +%s) - $(stat -c %Y "$LOG")) / 60 )); LAST=$(tail -c 2000 "$LOG" | tr "\r" "\n" | grep -v "^\s*$" | tail -1 | cut -c1-110); fi
    G=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | head -1)
    echo "gpu=${G} log=$(basename "${LOG:-none}") age=${AGE:-?}m | ${LAST}"' 2>/dev/null) || OUT="UNREACHABLE (gone?)"
  printf '%-18s %s\n' "$L" "$OUT"
done
