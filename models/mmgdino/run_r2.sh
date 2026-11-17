#!/bin/bash
# Round-2 auto-finisher (E3 data scaling / E4 mid), one run per box. Same recipe as the
# seed-0 peft command (run_seed.sh), changing only what the experiment changes:
#   E3: --train-dir <clip-grouped subset> and a scaled --epochs cap
#   E4: --arm mid (peft + Swin-B stage 4 at lr x 0.1)
# Then predict valid + test ONCE from the val-selected best/, push to private HF, FINISHED.
#   setsid nohup bash run_r2.sh <run> <arm> <epochs> [subset_id] > /workspace/run_r2.log 2>&1 < /dev/null &
set -x
RUN=${1:?run}; ARM=${2:?arm}; EPOCHS=${3:?epochs}; SUBSET=${4:-}
EXTRA=""
[ -n "$SUBSET" ] && EXTRA="--train-dir /workspace/data/subsets/$SUBSET/train"
pip install -q transformers==4.57.3 scipy==1.17.1 pycocotools > /workspace/pip.log 2>&1
cd /workspace/ffm/models/mmgdino
python train.py --arm $ARM --out /workspace/runs/$RUN --epochs $EPOCHS --bs 4 --accum 1 --seed 0 $EXTRA > /workspace/$RUN.log 2>&1
[ -f /workspace/runs/$RUN/best/selection.json ] || { echo "NO best/ for $RUN" | tee -a /workspace/finish.log; exit 1; }
python predict.py --ckpt /workspace/runs/$RUN/best --split valid --out /workspace/runs/$RUN/valid.json >> /workspace/$RUN.log 2>&1
python predict.py --ckpt /workspace/runs/$RUN/best --split test --out /workspace/runs/$RUN/test.json >> /workspace/$RUN.log 2>&1
python push_hf.py /workspace/runs/$RUN/best ortizeg/ffm-mmgdino-$RUN >> /workspace/$RUN.log 2>&1 || echo "HF PUSH FAILED $RUN" >> /workspace/finish.log
echo "FINISHED $RUN $(date -u)" | tee -a /workspace/finish.log
