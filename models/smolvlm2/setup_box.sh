#!/usr/bin/env bash
set -e
pip install -q "transformers==5.2.0" "peft==0.18.1" "bitsandbytes==0.49.2" "accelerate==1.12.0" num2words pycocotools huggingface_hub safetensors 2>&1 | tail -3
python -c "import torch,transformers,peft,bitsandbytes;print(torch.__version__,transformers.__version__,peft.__version__,bitsandbytes.__version__,torch.cuda.is_available())"
export HF_TOKEN=$(cat /root/.hf_token)
python -c "from huggingface_hub import snapshot_download;print(snapshot_download('HuggingFaceTB/SmolVLM2-2.2B-Instruct'))"
