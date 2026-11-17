#!/usr/bin/env bash
# On the vast box: clone DEIMv2 at the pinned commit, install deps, fetch the COCO
# DEIMv2-M checkpoint from HF and wrap it for train.py -t, drop our configs in.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=f005f50ce565e63f6c298feccb51901a98c3d035
cd /workspace
[ -d DEIMv2 ] || git clone -q https://github.com/Intellindust-AI-Lab/DEIMv2
cd DEIMv2 && git checkout -q "$COMMIT"
# torch 2.5.1 / torchvision 0.20.1 already in the image; install the rest only
# NB: upstream requirements.txt lists transformers/calflops unpinned; pip then pulls a newer torch.
# Neither is used by train/eval, so skip them and keep the image torch 2.5.1.
pip install -q "faster-coco-eval>=1.6.7" PyYAML tensorboard scipy "huggingface_hub<1" safetensors "torch==2.5.1" "torchvision==0.20.1" --extra-index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -2
cp "$HERE"/configs/*.yml configs/deimv2/
mkdir -p /workspace/ckpts
export HF_TOKEN="$(cat /root/.hf_token)"
[ -f /workspace/ckpts/deimv2_m_coco.pth ] || python3 "$HERE/hf_to_pth.py" Intellindust/DEIMv2_DINOv3_M_COCO \
  c5db2fc6f4d9e59635cfc2effaf097bc9a293beb /workspace/ckpts/deimv2_m_coco.pth
python3 -c "import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name(0))"
