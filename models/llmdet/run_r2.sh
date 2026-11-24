#!/usr/bin/env bash
# Round 2 (E3 data scaling, E4 mid) on its own box: train -> predict valid+test once -> push HF.
#   bash run_r2.sh <run> <arm> [subset_id]      e.g. run_r2.sh peft_frac25_d0 peft frac25_draw0
#                                                     run_r2.sh mid mid
# Seed-0 peft recipe (batch 2 x accum 2, lr 1e-4, cosine, patience 5). Full train set: 20-epoch
# cap. Subsets: the epoch cap is scaled so the cap's optimizer steps match the full run's cap
# (20 x 116 = 2320 steps), and patience may not stop before 60% of the full seed-0 peft run's
# steps (18 epochs x 116 = 2088 -> 1253 steps). Both are written to /workspace/<run>.plan.
set -u
RUN=$1; ARM=$2; SUB=${3:-}
cd /workspace/ffm/models/llmdet
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "$SUB" ]; then
  ROOT=/workspace/data/subsets/$SUB
  read -r N CAP MIN <<<"$(python -c "
import json,math;n=len(json.load(open('$ROOT/train/_annotations.coco.json'))['images']);spe=(n//2)//2
print(n, math.ceil(2320/spe), math.ceil(0.6*2088/spe))")"
else
  ROOT=/workspace/data/merged5; N=464; CAP=20; MIN=0
fi
echo "run=$RUN arm=$ARM subset=${SUB:-full} n_images=$N epoch_cap=$CAP min_epochs=$MIN" | tee /workspace/$RUN.plan
setsid nohup python train.py --arm $ARM --batch 2 --accum 2 --epochs $CAP --patience 5 --min-epochs $MIN \
  --seed 0 --train-root $ROOT --out /workspace/runs/$RUN > /workspace/$RUN.log 2>&1 < /dev/null &
sleep 5
setsid nohup bash auto_finish.sh $ARM $RUN "[t]rain.py --arm $ARM" $CAP $MIN > /workspace/finish.log 2>&1 < /dev/null &
echo launched
