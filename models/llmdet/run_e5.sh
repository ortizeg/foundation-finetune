#!/usr/bin/env bash
# Round 2 E5 (reverse resolution parity) on its own box: train -> predict valid+test once -> push HF.
#   bash run_e5.sh <run> <arm> <seed>        e.g. run_e5.sh peft_640_s1 peft 1
# Identical to the round-1 recipe (batch 2 x accum 2, lr 1e-4, cosine, 20-epoch cap, patience 5)
# except the resize: long side capped at 640 for train AND eval (--long-cap 640). All frames
# are 1920x1080, and every train scale (short 480..800) and the test short side (800) exceed
# 360, so the long cap always binds: every image is 640x360 (the mmdet equivalent is
# Resize scale=(640, 640) keep_ratio=True; multi-scale collapses to one scale).
set -u
RUN=$1; ARM=$2; SEED=$3
# full arm: round-1 extras (wd 0.05, Swin drop-path 0.2), as in run_arms.sh
EXTRA=""; [ "$ARM" = full ] && EXTRA="--wd 0.05 --drop-path 0.2"
cd /workspace/ffm/models/llmdet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "run=$RUN arm=$ARM seed=$SEED long_cap=640 epoch_cap=20 patience=5" | tee /workspace/$RUN.plan
setsid nohup python train.py --arm $ARM --batch 2 --accum 2 --epochs 20 --patience 5 \
  --long-cap 640 --seed $SEED $EXTRA --out /workspace/runs/$RUN > /workspace/$RUN.log 2>&1 < /dev/null &
sleep 5
PREDICT_ARGS="--long-cap 640" setsid nohup bash auto_finish.sh $ARM $RUN "[t]rain.py --arm $ARM" 20 0 \
  > /workspace/finish.log 2>&1 < /dev/null &
echo launched
