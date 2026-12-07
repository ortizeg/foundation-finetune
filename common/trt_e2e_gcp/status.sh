#!/usr/bin/env bash
# One line per VM: last meaningful line of box.log / run.log
FF="$(cd "$(dirname "$0")/../.." && pwd)"
for i in ${IDS:-0 1 2 3 4 5}; do
  source "$FF/vast/instances/ffm-e2egcp-$i.env"
  echo "== $i: $(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=10 -p $SSH_PORT root@localhost \
    'tail -c 300 /workspace/box.log | tail -2; echo ---; grep -v "libprotobuf\|DEBUG\|INFO\|^\[" /workspace/out/run.log 2>/dev/null | tail -3' 2>&1 | tr '\n' '|')"
done
