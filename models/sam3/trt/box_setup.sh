#!/usr/bin/env bash
# T4 box, round 2 of the SAM 3 TensorRT debug: install, fetch best.pt, export + fold the ONNX.
#   nohup bash models/sam3/trt/box_setup.sh > /workspace/setup.log 2>&1 &
set -uo pipefail
cd /workspace/ffm
bash models/sam3/setup_box.sh
pip install -q onnx==1.16.2 onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 polygraphy onnx-graphsurgeon 2>&1 | tail -2
mkdir -p /workspace/t4
python3 - <<'PY'
from huggingface_hub import hf_hub_download
import shutil
t = open("/root/.hf_token").read().strip()
shutil.copy(hf_hub_download("ortizeg/ffm-sam3-full", "best.pt", token=t), "/workspace/t4/best.pt")
PY
cd /workspace/ffm/models/sam3
python3 trt/export_onnx.py --ckpt /workspace/t4/best.pt --out /workspace/t4/sam3_raw.onnx \
  --check-dir /workspace/data/merged5/valid
python3 trt/fold_if.py /workspace/t4/sam3_raw.onnx /workspace/t4/sam3_full.onnx
echo SETUPDONE
