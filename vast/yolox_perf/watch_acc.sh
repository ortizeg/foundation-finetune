#!/usr/bin/env bash
# Emit new finish.log lines (start/FINISHED/FAILED/CHAIN DONE) from the GCP accuracy boxes; exit when all chains are done.
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
declare -A seen 2>/dev/null
mkdir -p /tmp/watch_acc
while true; do
  done_n=0
  for s in 0 1 2; do
    source "$FF/vast/instances/ffm-yoloxacc-s$s.env"
    out=$(ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ConnectTimeout=20 -p $SSH_PORT root@localhost "grep -E '^start|FINISHED|FAILED|CHAIN DONE' /workspace/finish.log" 2>/dev/null) || { echo "s$s unreachable (tunnel?)" > /tmp/watch_acc/err$s; continue; }
    echo "$out" | grep -v '^$' | sed "s/^/s$s: /" > /tmp/watch_acc/new$s
    touch /tmp/watch_acc/old$s
    comm -13 <(sort /tmp/watch_acc/old$s) <(sort /tmp/watch_acc/new$s)
    cp /tmp/watch_acc/new$s /tmp/watch_acc/old$s
    grep -q "CHAIN DONE" /tmp/watch_acc/new$s && done_n=$((done_n+1))
  done
  [ $done_n -eq 3 ] && { echo "ALL ACC CHAINS DONE"; exit 0; }
  sleep 120
done
