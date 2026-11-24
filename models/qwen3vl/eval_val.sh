#!/bin/bash
# Val predictions for every saved epoch of the LoRA arms (+ zero-shot base at the
# same native resolution), one vLLM engine per base model.
set -x
cd /workspace/ffm/models/qwen3vl
export HF_TOKEN=$(cat /root/.hf_token) VLLM_USE_FLASHINFER_SAMPLER=0
for size in 8b 4b; do
  M=Qwen/Qwen3-VL-${size^^}-Instruct
  L=(); for d in /workspace/ckpt/peft$size/epoch_*; do L+=(--lora "$d"); done
  python predict.py --model $M --split valid --include-base "${L[@]}" --out-dir /workspace/preds/peft$size
done
echo EVAL_DONE
