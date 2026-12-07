#!/usr/bin/env bash
# Runs after the timing chain: OWLv2 (SIGPIPE fix), then the rows whose first timing is
# invalid (YOLO26m@1280 export) or hit CPU-quota throttling (pinned to 10 cores).
set -uo pipefail
while ! grep -q CHAINDONE /workspace/fdet.log; do sleep 60; done
export HF_TOKEN="$(cat /root/.hf_token)"
R=/workspace/rerun; mkdir -p $R
thr() { grep -E "nr_throttled|throttled_usec" /sys/fs/cgroup/cpu.stat | tr '\n' ' '; }
step() { echo "=== $1 start $(date -u +%T) $(thr)"; ( set -eo pipefail; "$1" ) > $R/$1.log 2>&1; echo "=== $1 exit $? $(date -u +%T) $(thr)"; }
# 10.24-core cgroup quota on a 32-CPU host: pinning to 10 CPUs keeps usage under quota.
PIN="env OMP_NUM_THREADS=8 taskset -c 0-9"

owlv2() { bash /workspace/fdet.sh owlv2; cat /workspace/trt/fdet/owlv2.log; grep -q T4DONE /workspace/trt/fdet/owlv2.log; }
yolo26m_export() {
  [ -d /workspace/v_y26 ] || python -m venv --system-site-packages /workspace/v_y26
  source /workspace/v_y26/bin/activate; export PATH=/workspace/v_y26/bin:$PATH
  printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pin.txt
  pip install -q -c /tmp/pin.txt --extra-index-url https://download.pytorch.org/whl/cu124 \
    ultralytics==8.4.21 onnx==1.16.2 onnxslim onnx-graphsurgeon onnxruntime tensorrt-cu12==10.3.0 2>&1 | tail -2
  pip uninstall -y -q opencv-python 2>/dev/null; pip install -q opencv-python-headless 2>&1 | tail -1
  cd /workspace/ckpt_y26
  python -c "
import onnx, ultralytics
from ultralytics import YOLO
print(ultralytics.__version__)
p = YOLO('best.pt').export(format='onnx', imgsz=1280, opset=17, simplify=True, dynamic=False)
shape = [d.dim_value for d in onnx.load(p).graph.output[0].type.tensor_type.shape.dim]
print('output', shape)
assert shape == [1, 300, 6], shape
import shutil; shutil.copy(p, '/workspace/trt/yolo26m_1280_s0.onnx')"
  cd /workspace/ffm/models/yoloe/trt
  $PIN python trt_eval.py --onnx /workspace/trt/yolo26m_1280_s0.onnx --imgsz 1280 --kind topk --out-dir $R
}
yoloe640_pinned() {
  source /workspace/v_yoloe/bin/activate; export PATH=/workspace/v_yoloe/bin:$PATH
  cd /workspace/ffm/models/yoloe/trt
  $PIN python trt_eval.py --onnx /workspace/trt/yoloe_full_640.onnx --imgsz 640 --kind topk --out-dir $R
}
deim_pinned() {
  cd /workspace/ffm
  python -c "
import json
m=[x for x in json.load(open('/workspace/det/manifest.json')) if x['name']=='deimm_640_e1_lr2']
json.dump(m, open('$R/manifest.json','w'))"
  cp /workspace/trt/det/deimm_640_e1_lr2.plan $R/ 2>/dev/null || cp /workspace/trt/det/*e1_lr2*.plan $R/
  PYTHONPATH=/workspace/ode_src $PIN python common/det_e2e.py $R/manifest.json --out $R
}
sam3_run() {
  source /workspace/v_sam/bin/activate; export PATH=/workspace/v_sam/bin:$PATH
  pip install -q tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 2>&1 | tail -2
  cd /workspace/ffm
  python models/sam3/trt/trt_run.py --onnx /workspace/trt/fdet/sam3/sam3.onnx --tag fp16 --outdir /workspace/trt/fdet/sam3
}
for s in owlv2 sam3_run yolo26m_export yoloe640_pinned deim_pinned; do step $s; done
echo RERUNDONE
