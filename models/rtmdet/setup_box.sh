#!/usr/bin/env bash
# On the vast box (image pytorch/pytorch:2.1.2-cuda12.1-cudnn8-devel, the stack of the published RTMDet-M run:
# mmcv 2.1.0 / mmdet 3.3.0 / numpy 1.26.4, see object-detection-training/.deploy_comparison/INSTANCES.md):
# install MMDetection without moving torch, fetch the official RTMDet-M COCO checkpoint (sha256 checked).
set -euo pipefail
cd /workspace
pip install -q "numpy==1.26.4" "mmengine==0.10.4" "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html 2>&1 | tail -2
pip install -q "mmdet==3.3.0" "numpy==1.26.4" pycocotools "huggingface_hub<1" opencv-python-headless "torch==2.1.2" 2>&1 | tail -2
[ -s rtmdet_m_coco.pth ] || curl -sSfL --retry 3 --max-time 600 -o rtmdet_m_coco.pth \
  https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth
echo "229f527ca88498e8894a778a62a878a322b4a3ea2cae09ea537d34b7e907792b  rtmdet_m_coco.pth" | sha256sum -c
python3 -c "import torch,mmcv,mmdet,numpy;from mmcv.ops import nms;print(torch.__version__,mmcv.__version__,mmdet.__version__,numpy.__version__,torch.cuda.get_device_name(0))"
