#!/usr/bin/env bash
# Round 2 E6 (E5 + matched augmentation) on its own box: train -> predict valid+test once -> push HF.
#   bash run_e6.sh <run> <seed>        e.g. run_e6.sh peft_640aug_s1 1
# Identical to E5 (run_e5.sh, peft arm, long cap 640 for train AND eval -> eval 640x360) except
# the train short-side list: round 1's 480..800 rescaled by r = 640/1333 (E5 eval long side /
# round-1 eval long side for 1920x1080, which is 1333x750), rounded. With the long cap 640 the
# realized train sizes are r x round-1's: 230x409 ... 353x628, and 360x640 for the two largest
# (round 1's 768/800 were capped at 750x1333 the same way). See docs/plans/llmdet.md "E6".
set -u
RUN=$1; SEED=$2; ARM=peft
SCALES=230,246,261,277,292,307,323,338,353,369,384
cd /workspace/ffm/models/llmdet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "run=$RUN arm=$ARM seed=$SEED scales=$SCALES long_cap=640 epoch_cap=20 patience=5" | tee /workspace/$RUN.plan
setsid nohup python train.py --arm $ARM --batch 2 --accum 2 --epochs 20 --patience 5 \
  --scales $SCALES --long-cap 640 --seed $SEED --out /workspace/runs/$RUN > /workspace/$RUN.log 2>&1 < /dev/null &
sleep 5
PREDICT_ARGS="--long-cap 640" setsid nohup bash auto_finish.sh $ARM $RUN "[t]rain.py --arm $ARM" 20 0 \
  > /workspace/finish.log 2>&1 < /dev/null &
echo launched
