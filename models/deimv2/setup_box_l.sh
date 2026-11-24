#!/usr/bin/env bash
# On the vast box (DEIMv2-L): reuse setup_box.sh (clone @ pinned commit, deps, configs),
# then fetch the COCO DEIMv2-L (DINOv3 ViT-S) checkpoint and wrap it for train.py -t.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
bash "$HERE/setup_box.sh"
export HF_TOKEN="$(cat /root/.hf_token)"
[ -f /workspace/ckpts/deimv2_l_coco.pth ] || python3 "$HERE/hf_to_pth.py" Intellindust/DEIMv2_DINOv3_L_COCO \
  6ce90ce18c14271c8ce145c35626d9a6544f881b /workspace/ckpts/deimv2_l_coco.pth
