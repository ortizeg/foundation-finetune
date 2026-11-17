#!/usr/bin/env bash
# Install PaliGemma 2 fine-tuning deps on a vast box (pytorch/pytorch:2.5.1-cuda12.4 image).
set -euo pipefail
pip install -q pycocotools huggingface_hub sentencepiece
# pin: unpinned installs pulled torch 2.15 and broke transformers imports (torchvision mismatch)
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install -q transformers==4.51.3 peft==0.15.2 accelerate==1.6.0
python - <<'PY'
import transformers, peft, torch
print("torch", torch.__version__, "transformers", transformers.__version__, "peft", peft.__version__)
PY
export HF_TOKEN=$(cat /root/.hf_token)
python -c "from huggingface_hub import snapshot_download as s; import os; print(s('google/paligemma2-3b-pt-448', token=os.environ['HF_TOKEN']))"
