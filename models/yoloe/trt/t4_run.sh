#!/usr/bin/env bash
# On a vast T4 (pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime, set up by vast/launch.sh):
# export the four YOLOE / YOLO-World arms to ONNX, build TRT 10.3 fp16 engines, time
# them (GPU compute + end to end) and dump valid predictions for the accuracy check.
#   nohup bash models/yoloe/trt/t4_run.sh > /workspace/trt/run.log 2>&1 &
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=/workspace/trt
mkdir -p $OUT
if ! python3 -c "import ultralytics, tensorrt, onnx_graphsurgeon" 2>/dev/null; then
  # Pin the image's torch: an unpinned resolve pulled torch 2.15+cu132 (no GPU on driver 580).
  printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pin.txt
  pip install -q -c /tmp/pin.txt --extra-index-url https://download.pytorch.org/whl/cu124 \
    ultralytics==8.4.163 onnx==1.16.2 onnxslim onnx-graphsurgeon onnxruntime tensorrt-cu12==10.3.0 \
    huggingface_hub 2>&1 | tail -3
  pip uninstall -y -q opencv-python 2>/dev/null; pip install -q opencv-python-headless 2>&1 | tail -1
fi
python3 -c "import torch, tensorrt, ultralytics; print(torch.__version__, tensorrt.__version__, ultralytics.__version__); torch.ones(1, device='cuda')" || { echo GPUFAIL; exit 1; }
cd "$HERE"
for spec in yoloe_full_640:640 yoloe_full:1280 yoloworld_full:1280 yoloworld_peft:1280; do
  arm=${spec%%:*}; sz=${spec##*:}
  echo "=== $arm $sz $(date -u +%T)"
  [ -f $OUT/$arm.onnx ] || python3 export.py --arm $arm --imgsz $sz --out-dir $OUT
  if [[ $arm == yoloe* ]]; then
    [ -f $OUT/${arm}_trt.json ] || python3 trt_eval.py --onnx $OUT/$arm.onnx --imgsz $sz --kind topk --out-dir $OUT
  else
    [ -f $OUT/${arm}_nms_trt.json ] || python3 trt_eval.py --onnx $OUT/${arm}_nms.onnx --imgsz $sz --kind nms --out-dir $OUT
    [ -f $OUT/${arm}_trt.json ] || python3 trt_eval.py --onnx $OUT/$arm.onnx --imgsz $sz --kind raw --out-dir $OUT
  fi
done
echo TRTDONE
