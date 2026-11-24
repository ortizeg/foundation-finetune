#!/usr/bin/env bash
# Round 2 E4 on-box auto-finisher for SAM 3 `mid` (nohup on the box):
# setup -> train (val selection, early stop) -> predict valid + test ONCE -> private HF push.
#   nohup bash /workspace/ffm/models/sam3/run_mid.sh > /workspace/run_mid.log 2>&1 &
set -uo pipefail
ARM=mid
log() { echo "$(date -u +%FT%TZ) $*" | tee -a /workspace/finish.log; }
cd /workspace/ffm
[ -d /workspace/sam3 ] || bash models/sam3/setup_box.sh || { log "FAILED setup"; exit 1; }
log "train start"
bash models/sam3/train.sh $ARM 20 5 2 8 > /workspace/$ARM.log 2>&1 || { log "FAILED train (see /workspace/$ARM.log)"; exit 1; }
B=/workspace/runs/$ARM/checkpoints/best.pt
[ -f "$B" ] || { log "FAILED no best.pt"; exit 1; }
log "train done: $(python -c "import json;d=json.load(open('/workspace/runs/$ARM/logs/ffm_selection.json'));print(d['best_epoch'],d['best_val_AP'],len(d['history']))")"
for s in valid test; do
  [ -f /workspace/out/$ARM/$s.json ] && continue  # test is predicted once, never re-run
  python models/sam3/predict.py --ckpt $B --split $s --out /workspace/out/$ARM/$s.json >> /workspace/predict_$ARM.log 2>&1 \
    || { log "FAILED predict $s"; exit 1; }
done
log "predict done"
python models/sam3/push_hf.py --arm $ARM --ckpt $B \
  --extra /workspace/runs/$ARM/logs/ffm_selection.json /workspace/sam3/sam3/train/configs/ffm/sam3_ffm_$ARM.yaml \
  >> /workspace/push_$ARM.log 2>&1 || { log "FAILED push"; exit 1; }
log "FINISHED"
