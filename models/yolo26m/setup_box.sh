#!/usr/bin/env bash
# One-time box setup: pinned Ultralytics + the COCO-pretrained yolo26m.pt.
set -euo pipefail
curl -sSf --max-time 20 -o /dev/null https://pypi.org/simple/ultralytics/ || { echo "NO PYPI ACCESS"; exit 9; }
# Pin what the E1 sweep resolved to (pip pulled torch 2.15.0 + CUDA 13 wheels): needs driver CUDA>=13.
pip install -q --timeout 30 "ultralytics==8.4.21" "torch==2.15.0" "torchvision==0.29.2" huggingface_hub onnx onnxslim 2>&1 | tail -2
# The pytorch image has no X libs: swap in headless OpenCV (same cv2 API, no libxcb).
V=$(pip show opencv-python 2>/dev/null | awk '/^Version/{print $2}')
pip uninstall -q -y opencv-python opencv-python-headless 2>/dev/null || true
pip install -q "opencv-python-headless${V:+==$V}"
python -c "import cv2;print('cv2',cv2.__version__)"
cd /workspace
[ -s yolo26m.pt ] || curl -sSfL --retry 3 --max-time 300 -o yolo26m.pt \
  https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt \
  || python -c "from ultralytics import YOLO; YOLO('yolo26m.pt')"
python -c "import ultralytics,torch;print('ultralytics',ultralytics.__version__,'torch',torch.__version__)"
ls -la /workspace/yolo26m.pt
