#!/usr/bin/env bash
# On-box auto-finisher for one YOLOX-M arm: setup -> train (published command + this arm's exp opts)
# -> predict valid + test ONCE from YOLOX's val-selected best_ckpt.pth -> ONNX export (legacy exporter,
# decode in graph, no NMS, as published) -> push private HF -> FINISHED in /workspace/finish.log.
#   setsid nohup bash run_arm.sh <arm> <seed> <predict_size> [exp opts...] > /workspace/run.log 2>&1 < /dev/null &
#   run_arm.sh yolox_1280_s0 0 1280 input_size "(1600,1600)" test_size "(1600,1600)" multiscale_range 10
set -x
ARM=${1:?arm}; SEED=${2:?seed}; SIZE=${3:?predict size}; shift 3
B=${B:-16}
# sweep arms: PREDICT_TEST=0 EXPORT=0 PUSH=0 (val dump only)
PREDICT_TEST=${PREDICT_TEST:-1}; EXPORT=${EXPORT:-1}; PUSH=${PUSH:-1}
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP=${EXP:-exps/default/yolox_m_basketball_merged5_adamw.py}
bash "$HERE/setup_box.sh" > /workspace/setup.log 2>&1 || { echo "SETUP FAILED $ARM" >> /workspace/finish.log; exit 1; }
cd /workspace/YOLOX
export PYTHONPATH=/workspace/YOLOX
# save_history_ckpt writes ~300 MB per eval; delete them in the background as the published runner did
( while true; do find YOLOX_outputs -name 'epoch_*_ckpt.pth' -mmin +1 -delete 2>/dev/null; sleep 60; done ) &
CLEANER=$!
T0=$(date +%s)
echo "start $(date -u +%FT%TZ) $ARM seed $SEED batch $B opts $*" >> /workspace/finish.log
python3 -m yolox.tools.train -f $EXP -expn "$ARM" -d 1 -b "$B" --fp16 -c /workspace/yolox_m.pth --cache ram -o \
  --logger tensorboard seed "$SEED" "$@" > /workspace/train_$ARM.log 2>&1
echo "train_seconds $(( $(date +%s) - T0 ))" > /workspace/train_time_$ARM.txt
kill $CLEANER 2>/dev/null
RUN=YOLOX_outputs/$ARM
if grep -q -E "Traceback|CUDA out of memory" /workspace/train_$ARM.log || [ ! -s $RUN/best_ckpt.pth ]; then
  echo "TRAIN FAILED $ARM" >> /workspace/finish.log; exit 1; fi
mkdir -p /workspace/out/$ARM; O=/workspace/out/$ARM
cp $RUN/best_ckpt.pth $RUN/train_log.txt /workspace/train_time_$ARM.txt $O/
python3 "$HERE/predict.py" --ckpt $O/best_ckpt.pth --split valid --size "$SIZE" --exp $EXP --out $O/valid.json >> /workspace/finish.log 2>&1
[ "$PREDICT_TEST" = 1 ] && python3 "$HERE/predict.py" --ckpt $O/best_ckpt.pth --split test --size "$SIZE" --exp $EXP --out $O/test.json >> /workspace/finish.log 2>&1
[ "$EXPORT" != 1 ] || python3 scripts/export_onnx_legacy.py -f $EXP -c $O/best_ckpt.pth --output-name $O/yolox_m_${ARM}_${SIZE}.onnx \
  --decode_in_inference --no-onnxsim test_size "($SIZE,$SIZE)" > /workspace/export_$ARM.log 2>&1 || echo "EXPORT FAILED $ARM" >> /workspace/finish.log
sha256sum $O/best_ckpt.pth $O/*.onnx 2>/dev/null > $O/sha256.txt
cp $EXP "$HERE/UPSTREAM" $O/ 2>/dev/null
[ "$PUSH" != 1 ] || HF_HUB_DISABLE_PROGRESS_BARS=1 python3 "$HERE/push_hf.py" $O "ortizeg/ffm-yolox-$ARM" >> /workspace/finish.log 2>&1 || echo "HF PUSH FAILED $ARM" >> /workspace/finish.log
echo "FINISHED $ARM $(date -u +%FT%TZ)" >> /workspace/finish.log
