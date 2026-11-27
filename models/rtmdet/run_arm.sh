#!/usr/bin/env bash
# On-box auto-finisher for one RTMDet-M arm: setup -> config (make_cfg.py) -> train (MMDetection's tools/train.py,
# torchrun 1 GPU as published) -> predict valid (+ test ONCE) from the val-selected best checkpoint -> push private HF
# -> FINISHED in /workspace/finish.log.
#   setsid nohup bash run_arm.sh <arm> <seed> [make_cfg opts...] > /workspace/run.log 2>&1 < /dev/null &
#   run_arm.sh rtm_sw_e100_lr1_s640 0 --epochs 100 --lr 5e-4 --scale 640 --test-size 640
set -x
ARM=${1:?arm}; SEED=${2:?seed}; shift 2
PREDICT_TEST=${PREDICT_TEST:-1}; PUSH=${PUSH:-1}
HERE="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"  # yolox_l1_hook (custom_imports of --model yolox)
[[ " $* " == *" --model yolox "* ]] && export NEED_RTM_CKPT=0
bash "$HERE/setup_box.sh" > /workspace/setup.log 2>&1 || { echo "SETUP FAILED $ARM" >> /workspace/finish.log; exit 1; }
# recipe-swap control (make_cfg.py --model yolox): official COCO yolox_m.pth -> MMDetection layout, checked for output
# equivalence against the official YOLOX code (tag 0.3.0) before training
if [[ " $* " == *" --model yolox "* ]]; then
  # (set -e is ignored inside a && / || list, so every step is chained explicitly)
  ( cd /workspace \
    && { Y=60076992b32da82951c90cfa7bd6ab70eba9eda243e08b940a396f60ac2d19b6
         for i in 1 2 3 4; do echo "$Y  yolox_m.pth" | sha256sum -c --quiet 2>/dev/null && break; rm -f yolox_m.pth
           curl -sSfL --retry 3 --max-time 1200 -o yolox_m.pth \
             https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_m.pth; done
         echo "$Y  yolox_m.pth" | sha256sum -c; } \
    && { for i in 1 2 3 4 5; do [ -f YOLOX_official/yolox/models/yolo_head.py ] && break; rm -rf YOLOX_official
           git clone -q --depth 1 --branch 0.3.0 https://github.com/Megvii-BaseDetection/YOLOX YOLOX_official || sleep 20; done
         [ -f YOLOX_official/yolox/models/yolo_head.py ]; } \
    && pip install -q loguru tabulate psutil thop \
    && python3 "$HERE/convert_yolox.py" --src yolox_m.pth --dst yolox_m_coco.pth --check-yolox-src YOLOX_official
  ) > /workspace/convert.log 2>&1 && grep -q "EQUIVALENCE OK" /workspace/convert.log \
    || { echo "CONVERT FAILED $ARM" >> /workspace/finish.log; exit 1; }
  tail -3 /workspace/convert.log >> /workspace/finish.log
fi
O=/workspace/out/$ARM; W=/workspace/work/$ARM; mkdir -p $O $W
python3 "$HERE/make_cfg.py" --out $O/$ARM.py --seed "$SEED" "$@" >> /workspace/finish.log 2>&1 || { echo "TRAIN FAILED $ARM (cfg)" >> /workspace/finish.log; exit 1; }
T0=$(date +%s)
echo "start $(date -u +%FT%TZ) $ARM seed $SEED opts $*" >> /workspace/finish.log
TRAIN=$(python3 -c "import mmdet,os;print(os.path.join(os.path.dirname(mmdet.__file__),'.mim/tools/train.py'))")
torchrun --nproc_per_node=1 --master_port=29511 "$TRAIN" $O/$ARM.py --work-dir $W --launcher pytorch > /workspace/train_$ARM.log 2>&1
echo "train_seconds $(( $(date +%s) - T0 ))" > $O/train_time_$ARM.txt
BEST=$(ls $W/best_coco_bbox_mAP_epoch_*.pth 2>/dev/null | head -1)
if grep -q -E "Traceback|CUDA out of memory" /workspace/train_$ARM.log || [ -z "$BEST" ]; then
  echo "TRAIN FAILED $ARM" >> /workspace/finish.log; exit 1; fi
cp "$BEST" $O/; cp /workspace/train_$ARM.log $O/train_log.txt
B=$O/$(basename "$BEST")
python3 "$HERE/predict.py" --cfg $O/$ARM.py --ckpt $B --split valid --out $O/valid.json --raw $O/valid_raw.npz >> /workspace/finish.log 2>&1
[ "$PREDICT_TEST" = 1 ] && python3 "$HERE/predict.py" --cfg $O/$ARM.py --ckpt $B --split test --out $O/test.json --raw $O/test_raw.npz >> /workspace/finish.log 2>&1
sha256sum $B > $O/sha256.txt
cp "$HERE/UPSTREAM" $O/ 2>/dev/null
[ "$PUSH" != 1 ] || HF_HUB_DISABLE_PROGRESS_BARS=1 python3 "$HERE/push_hf.py" $O "ortizeg/ffm-rtmdet-$ARM" >> /workspace/finish.log 2>&1 || echo "HF PUSH FAILED $ARM" >> /workspace/finish.log
echo "FINISHED $ARM $(date -u +%FT%TZ)" >> /workspace/finish.log
