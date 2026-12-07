#!/usr/bin/env bash
# DEIMv2-L: ONNX Runtime scores 0.705 (export is right) but TRT fp16 scores 0.00, also with
# norm layers in fp32. Second build: DINOv3 backbone in fp32 too. Then GPU compute for M and L.
set -uo pipefail
source /workspace/v_deimv2/bin/activate; cd /workspace/ffm
F=/workspace/trt/fdet/deimv2; N=/workspace/pinned/deimv2_fp32norm; R=/workspace/pinned/deimv2_fp32bb; mkdir -p $R
PIN="env OMP_NUM_THREADS=8 taskset -c 0-9"
python -c "
import sys; sys.path.insert(0,'.')
from common.trt_gen import build
build('$F/l.onnx', '$R/deimv2_l.plan', fp32_ops=('/model/backbone/','norm','Norm','ReduceMean','Pow'),
      static_profiles=[{'images':(1,3,640,640),'orig_target_sizes':(1,2)}])" > $R/build_l.log 2>&1 || { echo BUILDFAIL; echo DEIMFIXDONE; exit 1; }
$PIN python models/deimv2/e2e_trt.py --onnx $F/l.onnx --name deimv2_l --out $R > $R/e2e_l.log 2>&1; echo "e2e l exit $?"
for spec in l:$R; do
  s=${spec%%:*}; d=${spec#*:}
  python -c "
import json, sys, torch, tensorrt as trt; sys.path.insert(0,'.')
from common.trt_time import time_engine
e=trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open('$d/deimv2_$s.plan','rb').read())
r=[time_engine(e, {'images':(1,3,640,640),'orig_target_sizes':(1,2)}, {'orig_target_sizes':torch.int64}, 200, 1000) for _ in range(2)]
json.dump({'runs':r,'reported_median_ms':r[-1]['median_ms'],'gpu':torch.cuda.get_device_name(0)}, open('$d/deimv2_${s}_gpu.json','w')); print(r)
" > $d/gpu_$s.log 2>&1; echo "gpu $s exit $?"
done
echo DEIMFIXDONE
