#!/bin/bash
# E5 auto-finisher (reverse resolution parity, docs/plans/round2.md): the round-1 peft command
# (run_seed.sh) with ONLY the resize changed to long side 640 (aspect kept; 1920x1080 -> 640x360)
# for train, in-loop val and predict: --max-size 640. Every round-1 train scale (short 672..896)
# exceeds the 640 cap, so train is fixed at 640x360 (+ hflip, as before).
# Then predict valid + test ONCE from the val-selected best/, push private HF, FINISHED.
#   setsid nohup bash run_e5.sh <seed> > /workspace/run_e5.log 2>&1 < /dev/null &
set -x
SEED=${1:?seed}
RUN=peft_640_s$SEED
pip install -q transformers==4.57.3 scipy==1.17.1 pycocotools > /workspace/pip.log 2>&1
cd /workspace/ffm/models/mmgdino
python train.py --arm peft --out /workspace/runs/$RUN --epochs 40 --bs 4 --accum 1 --seed $SEED --max-size 640 > /workspace/$RUN.log 2>&1
[ -f /workspace/runs/$RUN/best/selection.json ] || { echo "NO best/ for $RUN" | tee -a /workspace/finish.log; exit 1; }
python predict.py --ckpt /workspace/runs/$RUN/best --split valid --max-size 640 --out /workspace/runs/$RUN/valid.json >> /workspace/$RUN.log 2>&1
python predict.py --ckpt /workspace/runs/$RUN/best --split test --max-size 640 --out /workspace/runs/$RUN/test.json >> /workspace/$RUN.log 2>&1
python push_hf.py /workspace/runs/$RUN/best ortizeg/ffm-mmgdino-$RUN >> /workspace/$RUN.log 2>&1 || echo "HF PUSH FAILED $RUN" >> /workspace/finish.log
echo "FINISHED $RUN $(date -u)" | tee -a /workspace/finish.log
