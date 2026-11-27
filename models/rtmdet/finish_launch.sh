#!/usr/bin/env bash
# Local: (re)start one RTMDet arm on its already-rented box, verifying each step: push models/rtmdet + common, check the
# raw dataset (re-upload if incomplete), prepare merged5, start run_arm.sh detached, confirm it is running.
#   PREDICT_TEST=0|1 models/rtmdet/finish_launch.sh <arm> <seed> [make_cfg opts...]
set -uo pipefail
ARM=$1; SEED=$2; shift 2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
DATA="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3"
source "$HERE/vast/instances/ffm-rtmdet-$ARM.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -p "$SSH_PORT" "root@$SSH_HOST")
q() { "${SSH[@]}" "$@" 2>/dev/null; }
q "pkill -f 'bash /workspace/ffm/models/rtmdet/run_arm' ; pkill -f 'bash /workspace/finish_launch'; mkdir -p /workspace/ffm /workspace/data/raw"
COPYFILE_DISABLE=1 tar -C "$HERE" --no-xattrs -czf - models/rtmdet common 2>/dev/null | q "tar -C /workspace/ffm -xzf - 2>/dev/null"
q "test -f /workspace/ffm/models/rtmdet/run_arm.sh -a -f /workspace/ffm/common/prepare_data.py" || { echo "$ARM: REPO PUSH FAILED"; exit 1; }
n=$(q "ls /workspace/data/raw/train /workspace/data/raw/valid /workspace/data/raw/test 2>/dev/null | wc -l")
if [ "${n:-0}" -lt 650 ]; then
  COPYFILE_DISABLE=1 tar -C "$DATA" --no-xattrs -czf - . 2>/dev/null | q "rm -rf /workspace/data/raw/* && tar -C /workspace/data/raw -xzf - 2>/dev/null"
  n=$(q "ls /workspace/data/raw/train /workspace/data/raw/valid /workspace/data/raw/test 2>/dev/null | wc -l")
  [ "${n:-0}" -ge 650 ] || { echo "$ARM: DATA UPLOAD FAILED ($n)"; exit 1; }
fi
q "test -s /root/.hf_token" || { printf '%s' "$(zsh -ic 'printf %s "$HF_KEY"' 2>/dev/null)" | q "cat > /root/.hf_token && chmod 600 /root/.hf_token"; }
q "cd /workspace/ffm && (python3 -c 'import pycocotools' 2>/dev/null || pip install -q pycocotools >/dev/null 2>&1); [ -f /workspace/data/merged5/test/_annotations.coco.json ] || python3 common/prepare_data.py --src /workspace/data/raw --out /workspace/data/merged5 >/dev/null; test -f /workspace/data/merged5/test/_annotations.coco.json" || { echo "$ARM: PREPARE FAILED"; exit 1; }
q "cd /workspace && rm -f finish.log && PREDICT_TEST=${PREDICT_TEST:-0} PUSH=1 setsid nohup bash /workspace/ffm/models/rtmdet/run_arm.sh $ARM $SEED $* > /workspace/run.log 2>&1 < /dev/null &"
sleep 5
q "pgrep -f 'bash /workspace/ffm/models/rtmdet/run_arm.sh $ARM ' >/dev/null" && echo "$ARM: RUNNING" || echo "$ARM: NOT RUNNING"
