#!/usr/bin/env bash
# Local: print labels whose box finish.log has FINISHED (one line each).
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
for f in "$HERE"/vast/instances/ffm-yolox-${1:-}*.env; do
  source "$f"; L=$(basename "$f" .env)
  ssh -n -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
    -p "$SSH_PORT" "root@$SSH_HOST" 'grep -aE "^(FINISHED|TRAIN FAILED|SETUP FAILED)" /workspace/finish.log 2>/dev/null' 2>/dev/null | sed "s/^/$L /"
done
