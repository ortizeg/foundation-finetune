#!/usr/bin/env bash
# On the box: launch both seed-0 arms concurrently on one 80 GB A100, plus their
# auto_finish watchers (predict valid+test with best/, push to private HF).
# Early-stop rule (lead, 2026-11-17): stop when val mAP has not improved for 5
# consecutive epochs, or at epoch 20 -> --epochs 20 --patience 5.
set -u
cd /workspace/ffm/models/llmdet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SEED=${SEED:-0}
nohup python train.py --arm peft --batch 2 --accum 2 --epochs 20 --patience 5 --seed "$SEED" \
  --out /workspace/runs/peft > /workspace/peft.log 2>&1 &
sleep 60
nohup python train.py --arm full --batch 2 --accum 2 --epochs 20 --patience 5 --seed "$SEED" \
  --wd 0.05 --drop-path 0.2 --out /workspace/runs/full > /workspace/full.log 2>&1 &
sleep 5
for a in peft full; do nohup bash auto_finish.sh "$a" > "/workspace/finish_$a.log" 2>&1 & done
echo launched
