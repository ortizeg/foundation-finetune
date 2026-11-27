#!/usr/bin/env bash
# On the vast box: recreate the published RTMDet-M run's stack (torch 2.1.2+cu121, mmcv 2.1.0, mmdet 3.3.0,
# numpy 1.26.4; object-detection-training/.deploy_comparison/INSTANCES.md). The box runs the widely cached
# pytorch/pytorch:2.5.1-cuda12.4 image (the 2.1.2 image took >40 min to pull on vast) and pip-installs torch 2.1.2+cu121
# over it, since mmcv 2.1.0 ships prebuilt CUDA ops only up to torch 2.1. Then fetch the official RTMDet-M COCO
# checkpoint (sha256 checked).
set -euo pipefail
cd /workspace
# torch 2.1.2 on PyPI is the cu121 build; download.pytorch.org is unreachable from some vast hosts. Retry for flaky networks.
for i in 1 2 3 4 5 6; do pip install -q "torch==2.1.2" "torchvision==0.16.2" 2>&1 | tail -2
  python3 -c "import torch,sys;sys.exit(not torch.__version__.startswith('2.1.2'))" && break; sleep 30; done
pip install -q "numpy==1.26.4" "mmengine==0.10.4" "mmcv==2.1.0" -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html 2>&1 | tail -2
pip install -q "mmdet==3.3.0" "numpy==1.26.4" pycocotools "huggingface_hub<1" opencv-python-headless "torch==2.1.2" "torchvision==0.16.2" 2>&1 | tail -2
if [ "${NEED_RTM_CKPT:-1}" = 1 ]; then  # the --model yolox control starts from converted YOLOX weights instead
[ -s rtmdet_m_coco.pth ] || curl -sSfL --retry 3 --max-time 600 -o rtmdet_m_coco.pth \
  https://download.openmmlab.com/mmdetection/v3.0/rtmdet/rtmdet_m_8xb32-300e_coco/rtmdet_m_8xb32-300e_coco_20220719_112220-229f527c.pth
echo "229f527ca88498e8894a778a62a878a322b4a3ea2cae09ea537d34b7e907792b  rtmdet_m_coco.pth" | sha256sum -c
fi
python3 -c "import torch,mmcv,mmdet,numpy;from mmcv.ops import nms;print(torch.__version__,mmcv.__version__,mmdet.__version__,numpy.__version__,torch.cuda.get_device_name(0))"
