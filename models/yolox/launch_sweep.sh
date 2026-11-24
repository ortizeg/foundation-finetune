#!/usr/bin/env bash
# Local: launch one stage-A sweep config (seed 0, 640 eval, val dump only, no push).
#   models/yolox/launch_sweep.sh <s800|s640> <lr mult 1|2|4> <mixup pct 50|0> ["<offer query>"]
set -euo pipefail
SC=$1; LR=$2; MX=$3
Q=${4:-'gpu_ram>=40 num_gpus=1 compute_cap>=800 cpu_arch=amd64 cpu_cores_effective>=16 cuda_max_good>=12.4 gpu_name in [A100_SXM4,A100_PCIE,RTX_4090,L40S,RTX_6000Ada,H100_SXM,H100_PCIE,H100_NVL,RTX_PRO_6000_WS,RTX_PRO_6000_S]'}
C=${SC}_lr${LR}_mx${MX}
if [ "$SC" = s800 ]; then IN=800,800; MR=5; else IN=640,640; MR=4; fi
BL=$(python3 -c "print(0.0004/64*$LR)"); MP=$(python3 -c "print($MX/100)")
HERE="$(cd "$(dirname "$0")" && pwd)"
LABEL=ffm-yolox-sw-$C PREDICT_TEST=0 EXPORT=0 PUSH=0 "$HERE/launch_arm.sh" sw_$C 0 640 "$Q" \
  input_size $IN test_size 640,640 multiscale_range $MR basic_lr_per_img $BL mixup_prob $MP
