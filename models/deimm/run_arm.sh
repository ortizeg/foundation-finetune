#!/usr/bin/env bash
# On-box auto-finisher for one DEIM-M arm: setup -> train -> select on val -> predict valid +
# test ONCE -> ONNX export (static 1x3xSxS, --check --simplify) -> push private HF -> FINISHED.
#   setsid nohup bash run_arm.sh <arm> <cfg> <seed> > /workspace/run.log 2>&1 < /dev/null &
#   e.g. run_arm.sh e1_lr1 deimm_bball_lr1 0      run_arm.sh 1280_s1 deimm_bball_1280_lr1 1
set -x
ARM=${1:?arm}; CFG=${2:?cfg}; SEED=${3:?seed}
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT=/workspace/out/$ARM
C=/workspace/DEIM/configs/deim_dfine/$CFG.yml
# SKIP_TRAIN=1 redoes only the post-train steps (select/predict/export/push) of a trained arm
[ "${SKIP_TRAIN:-0}" = 1 ] || bash "$HERE/setup_box.sh" || { echo "SETUP FAILED $ARM" >> /workspace/finish.log; exit 1; }
ulimit -n 65536
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /workspace/DEIM
T0=$(date +%s)
[ "${SKIP_TRAIN:-0}" = 1 ] || python3 train.py -c "$C" -t /workspace/ckpts/deim_dfine_m_coco.pth --use-amp --seed "$SEED" --output-dir "$OUT" > /workspace/train_$ARM.log 2>&1
[ "${SKIP_TRAIN:-0}" = 1 ] || echo "train_seconds $(( $(date +%s) - T0 ))" > /workspace/train_time_$ARM.txt
STOP=$(python3 -c "
import sys;sys.path.insert(0,'.')
from engine.core import YAMLConfig
print(YAMLConfig('$C').yaml_cfg['train_dataloader']['collate_fn']['stop_epoch'])")
CK=$(python3 "$HERE/select_ckpt.py" "$OUT" "$STOP") || { echo "SELECT FAILED $ARM" >> /workspace/finish.log; exit 1; }
python3 "$HERE/predict.py" --cfg "$C" --ckpt "$CK" --split valid --out "$OUT/valid.json"
python3 "$HERE/predict.py" --cfg "$C" --ckpt "$CK" --split test --out "$OUT/test.json"
# ONNX: upstream export with a batch-1 trace at the config resolution
S=$(python3 -c "
import sys;sys.path.insert(0,'.')
from engine.core import YAMLConfig
print(YAMLConfig('$C').yaml_cfg['eval_spatial_size'][0])")
sed "s/torch.rand(32, 3, 640, 640)/torch.rand(1, 3, $S, $S)/; s/torch.tensor(\[\[640, 640\]\])/torch.tensor([[$S, $S]])/" \
  tools/deployment/export_onnx.py > tools/deployment/export_onnx_b1.py
cp "$CK" /workspace/hf_$ARM.pth 2>/dev/null; mkdir -p /workspace/hf/$ARM
python3 tools/deployment/export_onnx_b1.py -c "$C" -r "$CK" --check --simplify && mv "${CK%.pth}.onnx" /workspace/hf/$ARM/deimm_${ARM}_${S}.onnx
mv /workspace/hf_$ARM.pth /workspace/hf/$ARM/$(basename "$CK")
cp "$C" "$OUT/log.txt" "$OUT/selection.json" "$HERE/../deimm/UPSTREAM.txt" /workspace/hf/$ARM/
HF_HUB_DISABLE_PROGRESS_BARS=1 python3 "$HERE/push_hf.py" /workspace/hf/$ARM ortizeg/ffm-deimm-$ARM
echo "FINISHED $ARM $(date -u)" >> /workspace/finish.log
