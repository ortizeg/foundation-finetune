#!/usr/bin/env bash
# Round-2 on-box auto-finisher for one YOLOE arm: setup -> train -> predict valid+test
# once (best.pt, imgsz 640) -> push private HF -> "FINISHED" in /workspace/finish.log.
#
#   nohup bash /workspace/ffm/models/yoloe/run_r2.sh <arm> [train.py args...] > /workspace/run.log 2>&1 &
#
#   run_r2.sh yoloe_full_640_frac25_d0 --arm full --subset /workspace/data/subsets/frac25_draw0
#   run_r2.sh yoloe_mid_640 --arm mid
#
# Needs yoloe-26x-seg.pt and mobileclip2_b.ts already scp'd into /workspace/w (the box
# cannot reach GitHub release assets).
set -euo pipefail
ARM=${1:?arm}; shift
FFM=/workspace/ffm/models/yoloe
OUT=/workspace/out/$ARM
mkdir -p "$OUT" /workspace/w
log() { echo "$(date -u +%FT%TZ) $*" | tee -a /workspace/finish.log; }

log "START $ARM"
pip install -q ultralytics==8.4.163 clip-anytorch huggingface_hub
pip uninstall -y -q opencv-python || true
pip install -q --force-reinstall --no-deps opencv-python-headless
log "SETUP done"

cd /workspace/w
python "$FFM/train.py" --model yoloe --imgsz 640 --batch 16 --epochs 80 --patience 20 \
  --name "$ARM" --project /workspace/runs "$@" 2>&1 | tee "$OUT/train.log"
RUN=/workspace/runs/$ARM
[ -f "$RUN/weights/best.pt" ] || { log "FAILED no best.pt"; exit 1; }
log "TRAIN done"

for s in valid test; do
  python "$FFM/predict.py" --weights "$RUN/weights/best.pt" --split $s --imgsz 640 --out "$OUT/$s.json"
done
cp "$RUN/results.csv" "$RUN/args.yaml" "$RUN/ffm_train_meta.json" "$OUT/"
log "PREDICT done"

python "$FFM/push_hf.py" "$RUN" "ortizeg/ffm-yoloe-${ARM//_/-}"
log "FINISHED $ARM"
