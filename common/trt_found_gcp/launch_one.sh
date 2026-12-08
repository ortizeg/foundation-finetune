#!/usr/bin/env bash
# launch_one.sh <idx> <zone>: dedicated n1-standard-8 + T4 (ffm-fgcp-<idx>), boot it (Docker + bundle),
# push the HF token. Env file: vast/instances/ffm-fgcp-<idx>.env (SSH via local IAP tunnel port 2250+idx).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; FF="$(cd "$HERE/../.." && pwd)"
I=${1:?idx}; Z=${2:?zone}; L=ffm-fgcp-$I
HF_KEY="${HF_KEY:-$(zsh -ic 'printf %s "$HF_KEY"' 2>/dev/null)}"
SPOT_ARGS="--provisioning-model STANDARD" ACC="type=nvidia-tesla-t4,count=1" DISK=${DISK:-250} PORT=$((2250+I)) \
  "$FF/vast/gcp_launch.sh" $L $Z n1-standard-8 > /tmp/$L.launch.log 2>&1 || { echo "FAILED $L: $(grep -m1 -i message /tmp/$L.launch.log)"; exit 1; }
source "$FF/vast/instances/$L.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -o ServerAliveInterval=30 -p $SSH_PORT root@localhost)
printf %s "$HF_KEY" | "${SSH[@]}" "cat > /root/.hf_token; chmod 600 /root/.hf_token"
"${SSH[@]}" "cat > /workspace_boot.sh" < "$HERE/vm_boot.sh"
"${SSH[@]}" "(setsid nohup bash /workspace_boot.sh > /boot.log 2>&1 < /dev/null &); echo BOOTING $L"
