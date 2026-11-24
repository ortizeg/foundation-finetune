#!/usr/bin/env bash
# On a T4 box: TensorRT 10.3 fp16 GPU-compute latency (common/trt_time.py, trtexec-equivalent, static batch 1)
# for every /workspace/t4/*_<size>.onnx, 2 same-config runs each (the yolo26m/deimm protocol). Prints T4DONE.
set -uo pipefail
pip install -q tensorrt-cu12==10.3.0 2>&1 | tail -2
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
cd /workspace/t4
for f in *.onnx; do
  S=$(echo "$f" | grep -oE '[0-9]+\.onnx$' | grep -oE '[0-9]+')
  python3 /workspace/ffm/common/trt_time.py "$f" --shape images:1x3x${S}x${S} --out "trt_${f%.onnx}.json"
done
echo T4DONE
