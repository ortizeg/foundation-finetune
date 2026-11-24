#!/usr/bin/env bash
# Install pinned upstream SAM 3 (+ training extras) on a vast box. Idempotent.
#   bash /workspace/ffm/models/sam3/setup_box.sh
# Image: pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel (upstream wants torch >= 2.7, CUDA >= 12.6).
set -euo pipefail
COMMIT=$(awk '/^commit:/{print $2}' /workspace/ffm/models/sam3/UPSTREAM)
if [ ! -d /workspace/sam3 ]; then
  git clone -q https://github.com/facebookresearch/sam3 /workspace/sam3
fi
cd /workspace/sam3 && git fetch -q origin && git checkout -q "$COMMIT"
# psutil/einops/pycocotools are imported by the image model / evaluator but not declared;
# setuptools<81 keeps pkg_resources (model_builder imports it).
pip install -q -e ".[train]" psutil einops pycocotools "setuptools<81" opencv-python-headless 2>&1 | grep -v "^\s*$" | tail -5 || true
python - <<'PY'
from huggingface_hub import login, hf_hub_download
login(token=open("/root/.hf_token").read().strip(), add_to_git_credential=False)
p = hf_hub_download("facebook/sam3", "sam3.pt")
print("checkpoint:", p)
import torch, sam3; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
