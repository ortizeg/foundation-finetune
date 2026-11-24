#!/usr/bin/env bash
# On-box, after selection: for an arm trained with PREDICT_TEST=0 EXPORT=0 PUSH=0, predict TEST once,
# export the ONNX, push private HF. Writes POSTED to /workspace/finish.log.
#   setsid nohup bash post_arm.sh <arm> <size> <hf_arm_name> > /workspace/post.log 2>&1 < /dev/null &
set -x
ARM=${1:?arm}; SIZE=${2:?size}; NAME=${3:-$1}
HERE="$(cd "$(dirname "$0")" && pwd)"
EXP=${EXP:-exps/default/yolox_m_basketball_merged5_adamw.py}
cd /workspace/YOLOX; export PYTHONPATH=/workspace/YOLOX
O=/workspace/out/$ARM
[ -s $O/test.json ] && { echo "TEST ALREADY PREDICTED $ARM" >> /workspace/finish.log; exit 1; }
python3 "$HERE/predict.py" --ckpt $O/best_ckpt.pth --split test --size "$SIZE" --exp $EXP --out $O/test.json >> /workspace/finish.log 2>&1
python3 scripts/export_onnx_legacy.py -f $EXP -c $O/best_ckpt.pth --output-name $O/yolox_m_${NAME}_${SIZE}.onnx \
  --decode_in_inference --no-onnxsim test_size "($SIZE,$SIZE)" > /workspace/export_$ARM.log 2>&1 || echo "EXPORT FAILED $ARM" >> /workspace/finish.log
sha256sum $O/best_ckpt.pth $O/*.onnx 2>/dev/null > $O/sha256.txt
cp $EXP "$HERE/UPSTREAM" $O/ 2>/dev/null
HF_HUB_DISABLE_PROGRESS_BARS=1 python3 "$HERE/push_hf.py" $O "ortizeg/ffm-yolox-$NAME" >> /workspace/finish.log 2>&1 || echo "HF PUSH FAILED $ARM" >> /workspace/finish.log
echo "POSTED $ARM as $NAME $(date -u +%FT%TZ)" >> /workspace/finish.log
