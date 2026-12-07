#!/usr/bin/env bash
# Create 6 dedicated T4 VMs (3 us-central1, 3 us-east1: 4-GPU regional quota each), push shard + token, start.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; FF="$(cd "$HERE/../.." && pwd)"
ZONES=(${ZONES_OVERRIDE:-us-central1-a us-central1-b us-central1-c us-east1-c us-east1-d us-east1-b})
IDX=(${IDX_OVERRIDE:-0 1 2 3 4 5})
HF_KEY="${HF_KEY:-$(zsh -ic 'printf %s "$HF_KEY"' 2>/dev/null)}"
for k in "${!IDX[@]}"; do i=${IDX[$k]}
 (
  L=ffm-e2egcp-$i; Z=${ZONES[$k]}
  SPOT_ARGS="--provisioning-model STANDARD" ACC="type=nvidia-tesla-t4,count=1" DISK=100 PORT=$((2230+i)) \
    "$FF/vast/gcp_launch.sh" $L $Z n1-standard-8 > /tmp/$L.launch.log 2>&1 || { echo "FAILED $L"; exit 1; }
  source "$FF/vast/instances/$L.env"
  SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $SSH_PORT root@localhost)
  "${SSH[@]}" "mkdir -p /workspace; cat > /workspace/shard$i.json" < "$HERE/shard$i.json"
  "${SSH[@]}" "cat > /workspace/box_run.sh" < "$HERE/box_run.sh"
  [ -n "$HF_KEY" ] && printf %s "$HF_KEY" | "${SSH[@]}" "cat > /root/.hf_token; chmod 600 /root/.hf_token"
  "${SSH[@]}" "(setsid nohup bash /workspace/box_run.sh $i > /workspace/box.log 2>&1 < /dev/null &); echo STARTED $L"
 ) &
done
wait
