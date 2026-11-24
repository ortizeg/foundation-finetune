#!/bin/bash
# Seed repeat of the peft arm (follow-up queue item 3): the exact run_all.sh peft command,
# only --seed changes. Then the auto-finisher: predict valid + test ONCE from the
# val-selected best/, push best/ to private ortizeg/ffm-mmgdino-peft_s<SEED>, print FINISHED.
#   setsid nohup bash run_seed.sh <seed> > /workspace/run_s<seed>.log 2>&1 < /dev/null &
set -x
SEED=${1:?seed}
RUN=peft_s$SEED
cd /workspace/ffm/models/mmgdino
python train.py --arm peft --out /workspace/runs/$RUN --epochs 40 --bs 4 --accum 1 --seed $SEED > /workspace/$RUN.log 2>&1
[ -f /workspace/runs/$RUN/best/selection.json ] || { echo "NO best/ for $RUN"; exit 1; }
python predict.py --ckpt /workspace/runs/$RUN/best --split valid --out /workspace/runs/$RUN/valid.json >> /workspace/$RUN.log 2>&1
python predict.py --ckpt /workspace/runs/$RUN/best --split test --out /workspace/runs/$RUN/test.json >> /workspace/$RUN.log 2>&1
python push_hf.py /workspace/runs/$RUN/best ortizeg/ffm-mmgdino-$RUN >> /workspace/$RUN.log 2>&1
echo "FINISHED $RUN $(date -u)"
