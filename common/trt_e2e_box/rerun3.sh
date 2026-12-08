#!/usr/bin/env bash
# One CPU setting (10 cpus, under the 10.24-core quota) for every fast row, plus DEIMv2
# (L export needed -o) and same-box GPU compute for the two 640 grounding engines.
set -uo pipefail
export HF_TOKEN="$(cat /root/.hf_token)"
R=/workspace/pinned; mkdir -p $R/det $R/yolo $R/deimv2 $R/gd
thr() { grep -E "nr_throttled" /sys/fs/cgroup/cpu.stat | tr '\n' ' '; }
step() { echo "=== $1 start $(date -u +%T) $(thr)"; ( set -eo pipefail; "$1" ) > $R/$1.log 2>&1; echo "=== $1 exit $? $(date -u +%T) $(thr)"; }
PIN="env OMP_NUM_THREADS=8 taskset -c 0-9"
venv() { source /workspace/v_$1/bin/activate; export PATH=/workspace/v_$1/bin:$PATH; }

deimv2() {
  venv deimv2; F=/workspace/trt/fdet/deimv2
  cd /workspace/DEIMv2
  python /workspace/ffm/models/deimv2/export_onnx_fixedrope.py -c configs/deimv2/deimv2_l_bball_full.yml -r $F/l.pth -o $F/l.onnx
  cd /workspace/ffm
  $PIN python models/deimv2/e2e_trt.py --onnx $F/m.onnx --name deimv2_m --out $R/deimv2
  $PIN python models/deimv2/e2e_trt.py --onnx $F/l.onnx --name deimv2_l --out $R/deimv2
}
closed() {
  cd /workspace/ffm
  cp /workspace/trt/det/*.plan $R/det/
  python -c "
import json
m=[x for x in json.load(open('/workspace/det/manifest.json')) if not x['name'].startswith('rtmdet')]
json.dump(m, open('$R/manifest.json','w'))"
  PYTHONPATH=/workspace/ode_src $PIN python common/det_e2e.py $R/manifest.json --out $R/det
}
gd640() {
  venv mmgd; export MMGD_MAX_SIZE=640; F=/workspace/trt/fdet
  cd /workspace/ffm/models/mmgdino/trt
  $PIN python trt_eval.py $F/mmgd_640/m.onnx --engine $F/mmgd_640/m.engine --valid-out $R/gd/mmgd_640_valid.json --e2e-out $R/gd/mmgd_640_e2e.json --name "MM-Grounding-DINO-B mmgd_640, TensorRT fp16"
  cd /workspace/ffm
  python -c "
import json, sys, tensorrt as trt, torch
sys.path.insert(0,'.')
from common.trt_time import time_engine
trt.init_libnvinfer_plugins(None,'')
e=trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open('$F/mmgd_640/m.engine','rb').read())
sh={e.get_tensor_name(i):tuple(e.get_tensor_shape(e.get_tensor_name(i))) for i in range(e.num_io_tensors) if e.get_tensor_mode(e.get_tensor_name(i))==trt.TensorIOMode.INPUT}
r=[time_engine(e, sh, {}, 200, 1000) for _ in range(2)]
json.dump({'shapes':{k:list(v) for k,v in sh.items()},'runs':r}, open('$R/gd/mmgd_640_gpu.json','w')); print(r)
"
}
llmdet640() {
  venv llmdet; export LLMDET_HW=360,640; F=/workspace/trt/fdet/llmdet_640
  mkdir -p $R/gd/llmdet_640; cp -n $F/llmdet_640.engine $F/llmdet.ref.pt $R/gd/llmdet_640/ 2>/dev/null || true
  cd /workspace/ffm
  $PIN python models/llmdet/trt/run_trt.py --onnx $F/llmdet_folded.onnx --tag llmdet_640 --outdir $R/gd/llmdet_640 --steps time,e2e
}
yoloe() {
  venv yoloe; cd /workspace/ffm/models/yoloe/trt
  for s in yoloe_full_640:640:topk yoloe_full:1280:topk yoloworld_full_nms:1280:nms yoloworld_peft_nms:1280:nms; do
    IFS=: read -r a z k <<< "$s"
    $PIN python trt_eval.py --onnx /workspace/trt/$a.onnx --imgsz $z --kind $k --out-dir $R/yolo
  done
}
for s in ${@:-deimv2 closed gd640 llmdet640 yoloe}; do step $s; done
echo PINDONE
