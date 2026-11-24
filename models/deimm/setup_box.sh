#!/usr/bin/env bash
# On the vast box: clone DEIM at the pinned commit, install train/eval/export deps without
# moving the image's torch 2.5.1, drop our configs in. The COCO checkpoint is copied to
# /workspace/ckpts/deim_dfine_m_coco.pth beforehand (scp from the local gdown copy; sha256 checked).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
COMMIT=09d35d53d39ee3145a1e61e3a989b28b9468d1dd
cd /workspace
[ -d DEIM ] || git clone -q https://github.com/ShihuaHuang95/DEIM
cd DEIM && git checkout -q "$COMMIT"
# calflops (imported unconditionally by engine/misc/profiler_utils.py) needs transformers;
# pin both and torch so pip cannot upgrade torch. numpy 1.26.4 as in the published run.
pip install -q "faster-coco-eval>=1.6.5" PyYAML tensorboard scipy calflops==0.3.2 "transformers==4.46.3" \
  "numpy==1.26.4" onnx==1.16.2 onnxsim ml_dtypes "huggingface_hub<1" "torch==2.5.1" "torchvision==0.20.1" \
  --extra-index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -2
cp "$HERE"/configs/*.yml configs/deim_dfine/
echo "2b6cd0582a4aa711f583982057b7fb0f3daebdd98e4dc168824714014c3219bc  /workspace/ckpts/deim_dfine_m_coco.pth" | sha256sum -c
python3 -c "import torch,torchvision,numpy;print(torch.__version__,torchvision.__version__,numpy.__version__,torch.cuda.get_device_name(0))"
