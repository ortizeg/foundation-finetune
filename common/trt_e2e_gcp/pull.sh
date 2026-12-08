#!/usr/bin/env bash
# Pull each VM's result JSONs (not the plans) into results/trt_e2e_gcp/vm<i>/
FF="$(cd "$(dirname "$0")/../.." && pwd)"
for i in ${IDS:-0 1 2 3 4 5}; do
  source "$FF/vast/instances/ffm-e2egcp-$i.env"
  D="$FF/results/trt_e2e_gcp/vm$i"; mkdir -p "$D"
  ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $SSH_PORT root@localhost \
    'cd /workspace/out && tar -cf - --exclude="*.plan" --exclude="*.failed.txt" *.json run.log 2>/dev/null; lscpu | grep "Model name" > /workspace/out/cpu.txt' | tar -xf - -C "$D" 2>/dev/null
  ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $SSH_PORT root@localhost \
    'lscpu | grep "Model name"' > "$D/cpu.txt"
done
