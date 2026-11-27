#!/usr/bin/env bash
# Local: rent one box for one RTMDet-M arm and start the on-box finisher (repo + data are copied by vast/launch.sh).
#   models/rtmdet/launch_arm.sh <arm> <seed> [make_cfg opts...]
#   RTM_Q='<offer query>' overrides the default 24 GB+ query (1280 arms need more memory).
set -euo pipefail
ARM=$1; SEED=$2; shift 2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
Q=${RTM_Q:-'gpu_ram>=24 num_gpus=1 compute_cap>=800 cpu_arch=amd64 cpu_cores_effective>=16 cuda_max_good>=12.1 gpu_name in [RTX_4090,A100_SXM4,A100_PCIE,L40S,RTX_6000Ada,H100_SXM,H100_PCIE]'}
L=ffm-rtmdet-$ARM
env -u HF_KEY "$HERE/vast/launch.sh" "$L" "$Q" pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel 80
source "$HERE/vast/instances/$L.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p "$SSH_PORT" "root@$SSH_HOST")
"${SSH[@]}" "cd /workspace && PREDICT_TEST=${PREDICT_TEST:-1} PUSH=${PUSH:-1} setsid nohup bash /workspace/ffm/models/rtmdet/run_arm.sh $ARM $SEED $* > /workspace/run.log 2>&1 < /dev/null & sleep 2; echo STARTED $ARM"
