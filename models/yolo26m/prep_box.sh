#!/usr/bin/env bash
# Local: rent one box (vast/launch.sh) and run setup_box.sh on it (no training yet).
#   models/yolo26m/prep_box.sh <label>
set -uo pipefail
LABEL=$1
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
"$HERE/vast/launch.sh" "$LABEL" 'gpu_name=RTX_4090 num_gpus=1 cuda_max_good>=13.0 inet_down>600 machine_id!=152108' || exit $?
source "$HERE/vast/instances/$LABEL.env"
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p "$SSH_PORT" "root@$SSH_HOST" \
  "bash /workspace/ffm/models/yolo26m/setup_box.sh > /workspace/setup.log 2>&1; tail -4 /workspace/setup.log; echo SETUP_DONE"
