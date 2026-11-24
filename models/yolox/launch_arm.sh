#!/usr/bin/env bash
# Local: rent one box for one YOLOX arm, push the YOLOX source archive, start the on-box finisher.
#   models/yolox/launch_arm.sh <arm> <seed> <size> "<offer query>" [exp opts...]
# HF token comes from ~/.zshrc via vast/launch.sh (env -u HF_KEY: the session env token is stale).
set -euo pipefail
ARM=$1; SEED=$2; SIZE=$3; Q=$4; shift 4
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
L=${LABEL:-ffm-yolox-$ARM}
env -u HF_KEY "$HERE/vast/launch.sh" "$L" "$Q" pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel 80
source "$HERE/vast/instances/$L.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p "$SSH_PORT" "root@$SSH_HOST")
"${SSH[@]}" "cat > /workspace/yolox_src.tgz" < "${YOLOX_SRC:?path to git archive of YOLOX 8d71c7f}"
"${SSH[@]}" "cd /workspace && EXP=${EXP:-exps/default/yolox_m_basketball_merged5_adamw.py} B=${B:-16} PREDICT_TEST=${PREDICT_TEST:-1} EXPORT=${EXPORT:-1} PUSH=${PUSH:-1} setsid nohup bash /workspace/ffm/models/yolox/run_arm.sh $ARM $SEED $SIZE $* > /workspace/run.log 2>&1 < /dev/null & sleep 2; echo STARTED $ARM"
