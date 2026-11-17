#!/usr/bin/env bash
# Box setup (pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel). Pins transformers 4.49.0 so the
# original microsoft/Florence-2-large remote code (the zero-shot row's checkpoint) runs.
set -euo pipefail
pip install -q "transformers==4.49.0" "peft==0.14.0" "accelerate==1.3.0" timm einops \
  loguru pycocotools safetensors "huggingface_hub<0.30" sentencepiece
python - <<'PY'
from huggingface_hub import HfApi
print("florence2 revision", HfApi().model_info("microsoft/Florence-2-large").sha)
PY
