#!/usr/bin/env bash
# Local: launch one YOLOX-M gap-study arm (docs/plans/yolox_gap.md) on its own vast box.
# The 640 E1 recipe (sw_s800_lr4_mx50) through the gap exp, plus this arm's knob opts.
# Predicts val + test once, exports ONNX, pushes private HF ortizeg/ffm-yolox-<arm>.
#   models/yolox/launch_gap.sh <arm> <seed> [knob opts...]
#   models/yolox/launch_gap.sh gap_giou_s0 0 iou_loss_type giou
set -euo pipefail
ARM=$1; SEED=$2; shift 2
HERE="$(cd "$(dirname "$0")" && pwd)"
Q=${GAP_Q:-'gpu_ram>=40 num_gpus=1 compute_cap>=800 cpu_arch=amd64 cpu_cores_effective>=16 cuda_max_good>=12.4 gpu_name in [A100_SXM4,A100_PCIE,RTX_4090,L40S,RTX_6000Ada,H100_SXM,H100_PCIE,H100_NVL,RTX_PRO_6000_WS,RTX_PRO_6000_S]'}
E1=(input_size 800,800 test_size 640,640 multiscale_range 5 basic_lr_per_img 2.5e-05 mixup_prob 0.5)
# a knob that sets basic_lr_per_img overrides E1's (YOLOX merges opts left to right)
EXP=/workspace/ffm/models/yolox/yolox_m_basketball_merged5_gap.py LABEL=ffm-yolox-$ARM \
  PREDICT_TEST=1 EXPORT=1 PUSH=1 "$HERE/launch_arm.sh" "$ARM" "$SEED" 640 "$Q" "${E1[@]}" "$@"
