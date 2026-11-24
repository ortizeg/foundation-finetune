#!/bin/bash
# E6 auto-finisher (E5 at 640 with round 1's multi-scale jitter restored, docs/plans/round2.md E6).
# Rule: every round-1 train scale x r, r = 640 / 1422.2 (round-1 eval long side for 1920x1080) = 0.45 exactly.
#   train short sides 672..896 -> 302,317,331,346,360,374,389,403 (long 537..716); train long cap 1600 x 0.45 = 720
#   (not binding). In-loop val and predict exactly as E5: short 800 capped at long side 640 -> 640x360.
# Logs the distinct train tensor shapes over the first 200 batches (train_log event train_shapes).
# Then predict valid + test ONCE from the val-selected best/, push private HF, FINISHED.
#   setsid nohup bash run_e6.sh <seed> > /workspace/run_e6.log 2>&1 < /dev/null &
set -x
SEED=${1:?seed}
RUN=peft_640aug_s$SEED
pip install -q transformers==4.57.3 scipy==1.17.1 pycocotools > /workspace/pip.log 2>&1
python -c "import pycocotools, transformers, scipy; print('deps ok', transformers.__version__)" || { echo "DEPS FAILED $RUN" | tee -a /workspace/finish.log; exit 1; }
cd /workspace/ffm/models/mmgdino
python train.py --arm peft --out /workspace/runs/$RUN --epochs 40 --bs 4 --accum 1 --seed $SEED \
  --scales 302,317,331,346,360,374,389,403 --max-size 720 --eval-short 800 --eval-max-size 640 \
  --shape-log-batches 200 > /workspace/$RUN.log 2>&1
[ -f /workspace/runs/$RUN/best/selection.json ] || { echo "NO best/ for $RUN" | tee -a /workspace/finish.log; exit 1; }
python predict.py --ckpt /workspace/runs/$RUN/best --split valid --max-size 640 --out /workspace/runs/$RUN/valid.json >> /workspace/$RUN.log 2>&1
python predict.py --ckpt /workspace/runs/$RUN/best --split test --max-size 640 --out /workspace/runs/$RUN/test.json >> /workspace/$RUN.log 2>&1
python push_hf.py /workspace/runs/$RUN/best ortizeg/ffm-mmgdino-$RUN >> /workspace/$RUN.log 2>&1 || echo "HF PUSH FAILED $RUN" >> /workspace/finish.log
echo "FINISHED $RUN $(date -u)" | tee -a /workspace/finish.log
