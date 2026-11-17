#!/usr/bin/env bash
# On-box auto-finisher for the paligemma2 `peft_896` arm (896 px recipe check).
# Same recipe as `peft` (LoRA r16/a32 + projector, 15 ep, effective batch 8, val-only
# selection, patience 4); only the base checkpoint changes to pt-896.
# Smoke test -> train (hard wall cap) -> predict VALID once -> push private HF -> FINISHED.
# Test is NOT predicted (needs separate approval).
#   nohup bash run_896.sh > /workspace/run_896.log 2>&1 &
set -uo pipefail
cd /workspace/ffm/models/paligemma2
M=google/paligemma2-3b-pt-896
OUT=/workspace/runs/peft_896
CAP_H=${CAP_H:-4.5}
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a /workspace/finish.log; }
bash setup_box.sh || { log "SETUP FAILED"; exit 1; }
export HF_TOKEN=$(cat /root/.hf_token) TOKENIZERS_PARALLELISM=false
python -c "from huggingface_hub import snapshot_download as s; import os; print(s('$M', token=os.environ['HF_TOKEN']))"
nvidia-smi --query-gpu=memory.used --format=csv,noheader -l 30 > /workspace/gpumem.log 2>&1 &

BS=2; ACC=4
log "smoke bs=$BS"
if ! python train.py --arm peft --model-id $M --out /workspace/runs/smoke --bs $BS --accum $ACC \
     --max-steps 4 --eval-limit 8 > /workspace/smoke.log 2>&1; then
  if grep -q "out of memory" /workspace/smoke.log; then BS=1; ACC=8; log "OOM at bs2 -> bs=1 accum=8"
    python train.py --arm peft --model-id $M --out /workspace/runs/smoke --bs $BS --accum $ACC \
      --max-steps 8 --eval-limit 8 > /workspace/smoke.log 2>&1 || { log "SMOKE FAILED"; exit 1; }
  else log "SMOKE FAILED"; exit 1; fi
fi
log "smoke ok: $(grep -E 'EVAL|trainable' /workspace/smoke.log | tr '\n' ' ')"
log "train bs=$BS accum=$ACC cap=${CAP_H}h"
T0=$(date +%s)
timeout "${CAP_H}h" python train.py --arm peft --model-id $M --out $OUT --bs $BS --accum $ACC > /workspace/train.log 2>&1
RC=$?; log "train rc=$RC hours=$(python -c "print(round(($(date +%s)-$T0)/3600,3))") best_epoch=$(cat $OUT/best_epoch.txt 2>/dev/null)"
[ -d $OUT/best ] || { log "NO BEST CHECKPOINT"; exit 1; }
python predict.py --ckpt $OUT/best --arm peft --model-id $M --split valid --out /workspace/valid.json > /workspace/predict_valid.log 2>&1 \
  || { log "PREDICT FAILED"; exit 1; }
log "valid: $(tail -1 /workspace/predict_valid.log)"
python push_hf.py $OUT/best ortizeg/ffm-paligemma2-peft_896 >> /workspace/finish.log 2>&1 || log "HF PUSH FAILED"
log "FINISHED"
