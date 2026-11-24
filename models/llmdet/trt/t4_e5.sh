#!/usr/bin/env bash
# E5 (640 input) TensorRT fp16 engine on a vast T4, same path as round 1's reported plugin_fp16:
# export (--static --msda-plugin, CPU) -> polygraphy fold -> run_trt (build, 2 timing runs,
# val dump, end-to-end). Input 1x3x360x640 (1920x1080 frames, long side 640).
#   bash t4_e5.sh <hf_repo>   (on the box; writes /workspace/t4/*, prints T4DONE)
set -eux
REPO=${1:-ortizeg/ffm-llmdet-peft_640_s0}
export LLMDET_HW=360,640
pip install -q transformers==4.57.1 kernels==0.10.5 pycocotools scipy huggingface_hub onnx==1.16.2 \
  onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 polygraphy onnx-graphsurgeon 2>&1 | tail -2
mkdir -p /workspace/t4 /workspace/ckpt
python -c "
from huggingface_hub import snapshot_download
snapshot_download('$REPO', local_dir='/workspace/ckpt', token=open('/root/.hf_token').read().strip())"
cd /workspace/ffm
python models/llmdet/trt/export_onnx.py --ckpt /workspace/ckpt --out /workspace/t4/llmdet.onnx \
  --device cpu --static --msda-plugin > /workspace/t4/export.log 2>&1
tail -4 /workspace/t4/export.log
cd /workspace/t4
polygraphy surgeon sanitize llmdet.onnx --fold-constants --num-passes 4 -o llmdet_folded.onnx > fold.log 2>&1
tail -2 fold.log
cd /workspace/ffm
python models/llmdet/trt/run_trt.py --onnx /workspace/t4/llmdet_folded.onnx --tag e5_640_fp16 \
  --outdir /workspace/t4 --steps build,time,valid,e2e > /workspace/t4/e5_640_fp16.log 2>&1
tail -5 /workspace/t4/e5_640_fp16.log
echo T4DONE
