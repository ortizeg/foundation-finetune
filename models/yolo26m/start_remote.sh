#!/usr/bin/env bash
# Local: set up a rented box and start one arm's on-box finisher.
#   ENVS="PREDICT_TEST=1 IMGSZ=640" models/yolo26m/start_remote.sh <label> <arm> [train.py flags...]
set -euo pipefail
LABEL=$1; ARM=$2; shift 2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p "$SSH_PORT" "root@$SSH_HOST" \
  "bash /workspace/ffm/models/yolo26m/setup_box.sh > /workspace/setup.log 2>&1; tail -3 /workspace/setup.log; \
   cd /workspace && ${ENVS:-} setsid nohup bash /workspace/ffm/models/yolo26m/run_arm.sh $ARM $* > /dev/null 2>&1 < /dev/null & sleep 60; tail -3 /workspace/$ARM.log"
