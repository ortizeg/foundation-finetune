#!/bin/bash
# Train peft then full sequentially on one GPU; after each, dump valid+test from the
# val-selected checkpoint (test predicted once) and push it to a private HF repo.
set -x
cd /workspace/ffm/models/mmgdino
for ARM in peft full; do
  if [ "$ARM" = peft ]; then EXTRA="--bs 4 --accum 1"; else EXTRA="--bs 2 --accum 2"; fi
  python train.py --arm $ARM --out /workspace/runs/$ARM --epochs 40 $EXTRA > /workspace/$ARM.log 2>&1
  python predict.py --ckpt /workspace/runs/$ARM/best --split valid --out /workspace/runs/$ARM/valid.json >> /workspace/$ARM.log 2>&1
  python predict.py --ckpt /workspace/runs/$ARM/best --split test --out /workspace/runs/$ARM/test.json >> /workspace/$ARM.log 2>&1
  python push_hf.py /workspace/runs/$ARM/best ortizeg/ffm-mmgdino-$ARM >> /workspace/$ARM.log 2>&1
done
echo ALLDONE > /workspace/ALLDONE
