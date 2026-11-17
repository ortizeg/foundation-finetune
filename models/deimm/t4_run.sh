#!/usr/bin/env bash
# On a T4 box: TensorRT 10.3 fp16 GPU-compute latency (common/trt_time.py, trtexec-equivalent,
# static batch 1) for the DEIM-M ONNX exports in /workspace/t4 (named *_<size>.onnx, made on the
# training boxes by run_arm.sh). Also re-times the published deim_m_640.onnx as a same-box anchor
# if it is present. Writes /workspace/t4/trt_<name>.json and prints T4DONE.
set -uo pipefail
pip install -q tensorrt-cu12==10.3.0 2>&1 | tail -2
cd /workspace/t4
for f in *.onnx; do
  S=$(echo "$f" | grep -oE '[0-9]+\.onnx$' | grep -oE '[0-9]+')
  python3 /workspace/ffm/common/trt_time.py "$f" --shape images:1x3x${S}x${S} \
    --shape orig_target_sizes:1x2:int64 --out "trt_${f%.onnx}.json"
done
echo T4DONE
