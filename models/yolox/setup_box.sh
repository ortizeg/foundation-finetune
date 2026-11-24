#!/usr/bin/env bash
# On the vast box (image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel = the published taxonomy-ablation
# torch 2.5.1+cu124): unpack the YOLOX fork at feat/taxonomy-ablation (8d71c7f = training code 64c55e2 +
# merged5 exp + scripts; /workspace/yolox_src.tgz, a `git archive` pushed by launch_arm.sh), install its
# deps without moving torch, fetch the official COCO yolox_m.pth (sha256 checked, as in RESULTS.md), and
# build datasets/basketball_merged5 with the fork's own scripts/build_basketball_datasets.py.
set -euo pipefail
cd /workspace
if [ ! -d YOLOX ]; then mkdir YOLOX && tar -C YOLOX -xzf yolox_src.tgz; fi
pip install -q loguru tabulate thop tqdm psutil tensorboard pycocotools "onnx==1.17.0" "huggingface_hub<1" \
  opencv-python-headless "torch==2.5.1" "torchvision==0.20.1" 2>&1 | tail -2
[ -s yolox_m.pth ] || curl -sSfL --retry 3 --max-time 300 -o yolox_m.pth \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth
echo "60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6  yolox_m.pth" | sha256sum -c
cd YOLOX
# the published export used the same one-line edit (RESULTS.md Step 3): _export -> export
sed -i 's/torch.onnx._export(/torch.onnx.export(/' tools/export_onnx.py
[ -d datasets/basketball_merged5 ] || python3 scripts/build_basketball_datasets.py --src /workspace/data/raw --out-root datasets > /workspace/dataset_build.txt
tail -3 /workspace/dataset_build.txt
python3 -c "import torch,cv2,numpy;print(torch.__version__,cv2.__version__,numpy.__version__,torch.cuda.get_device_name(0))"
