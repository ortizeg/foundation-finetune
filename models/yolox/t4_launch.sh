#!/usr/bin/env bash
# Local: rent a verified T4 (label ffm-yolox-t4), copy ONNX files, run t4_run.sh detached on the box.
#   models/yolox/t4_launch.sh <onnx>...
set -euo pipefail
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
L=ffm-yolox-t4
FFM_WAIT_MIN=25 env -u HF_KEY "$HERE/vast/launch.sh" $L 'gpu_name=Tesla_T4 num_gpus=1'
source "$HERE/vast/instances/$L.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -p "$SSH_PORT" "root@$SSH_HOST")
"${SSH[@]}" -n "mkdir -p /workspace/t4"
tar -C "$HERE/models" -czf - yolox | "${SSH[@]}" "tar -C /workspace/ffm/models -xzf -"
for f in "$@"; do "${SSH[@]}" "cat > /workspace/t4/$(basename "$f")" < "$f"; done
"${SSH[@]}" -n "(setsid nohup bash /workspace/ffm/models/yolox/t4_run.sh > /workspace/t4/t4.log 2>&1 < /dev/null &); echo T4STARTED"
