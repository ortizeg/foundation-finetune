#!/usr/bin/env bash
# Round-2 box setup (image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel). Same pins as round 1
# (see UPSTREAM). Never install accelerate: it pulls torch>=2.6 and breaks torchvision.
set -e
pip install -q transformers==4.57.1 kernels==0.10.5 pycocotools scipy huggingface_hub 2>&1 | tail -2
python -c "import torch,torchvision,transformers,kernels;print(torch.__version__,torchvision.__version__,transformers.__version__,kernels.__version__ if hasattr(kernels,'__version__') else '');import torchvision.ops as o;o.nms(torch.zeros(1,4).cuda(),torch.zeros(1).cuda(),0.5)"
pip show accelerate >/dev/null 2>&1 && echo "WARNING accelerate installed" || true
