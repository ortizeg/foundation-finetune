#!/usr/bin/env bash
# On a vast T4 (pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime): export the fine-tuned OWLv2
# to a to-boxes ONNX, build + time a TensorRT 10.3 fp16 engine, dump val, time e2e.
#   nohup bash models/owlv2/trt/t4_run.sh full > /workspace/t4/run.log 2>&1 &
set -euo pipefail
ARM=${1:-full}
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p /workspace/t4
pip install -q transformers==4.51.3 onnx==1.16.2 tensorrt-cu12==10.3.0 opencv-python-headless \
  scipy pycocotools 2>&1 | tail -2
export HF_TOKEN="$(cat /root/.hf_token)"
REF=$(ls /workspace/data/merged5/valid/*.jpg | sed -n 1p)  # head would SIGPIPE under pipefail
[ -f /workspace/t4/owlv2.onnx ] || python3 "$HERE/export_onnx.py" --model "ortizeg/ffm-owlv2-$ARM" \
  --out /workspace/t4/owlv2.onnx --ref-image "$REF"
python3 "$HERE/run_trt.py" --onnx /workspace/t4/owlv2.onnx --work /workspace/t4 --tag fp16
echo T4DONE
