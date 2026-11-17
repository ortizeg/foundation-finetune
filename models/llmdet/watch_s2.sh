#!/usr/bin/env bash
# Seed-2 peft run on its own A100 (label ffm-llmdet-s2): same command as peft_s1, seed 2,
# plus the auto-finish watcher (bracketed pattern so pkill cannot match this watcher).
cd /workspace/ffm/models/llmdet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid nohup python train.py --arm peft --batch 2 --accum 2 --epochs 20 --patience 5 --seed 2 \
  --out /workspace/runs/peft_s2 > /workspace/peft_s2.log 2>&1 < /dev/null &
sleep 5
setsid nohup bash auto_finish.sh peft peft_s2 "[t]rain.py --arm peft.*seed 2" > /workspace/finish_peft_s2.log 2>&1 < /dev/null &
echo launched
