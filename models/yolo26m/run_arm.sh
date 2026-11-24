#!/usr/bin/env bash
# On-box auto-finisher for one arm: train -> predict valid (+ test if PREDICT_TEST=1) -> push HF -> FINISHED.
#   PREDICT_TEST=1 IMGSZ=640 bash run_arm.sh <arm> [train.py flags...]
#   PRED_IMGSZ (default IMGSZ) sets the predict size; PUSH_HF=0 skips the HF push (sweep arms).
# Logs: /workspace/<arm>.log (train), /workspace/finish.log (this script).
set -uo pipefail
ARM=$1; shift
IMGSZ=${IMGSZ:-640}
PRED_IMGSZ=${PRED_IMGSZ:-$IMGSZ}
cd /workspace/ffm/models/yolo26m
{
  echo "start $(date -u +%FT%TZ) $ARM $*"
  python train.py --name "$ARM" --imgsz "$IMGSZ" "$@" > "/workspace/$ARM.log" 2>&1
  RUN=/workspace/runs/$ARM
  [ -s "$RUN/weights/best.pt" ] || { echo "TRAIN FAILED"; exit 1; }
  python predict.py --weights "$RUN/weights/best.pt" --split valid --imgsz "$PRED_IMGSZ" --out "$RUN/valid.json"
  if [ "${PREDICT_TEST:-0}" = 1 ]; then
    python predict.py --weights "$RUN/weights/best.pt" --split test --imgsz "$PRED_IMGSZ" --out "$RUN/test.json"
  fi
  if [ "${PUSH_HF:-1}" = 1 ]; then python push_hf.py "$RUN" "ortizeg/ffm-yolo26m-$ARM" || echo "HF PUSH FAILED"; fi
  echo "FINISHED $ARM $(date -u +%FT%TZ)"
} >> /workspace/finish.log 2>&1
