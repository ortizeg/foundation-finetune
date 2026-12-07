#!/usr/bin/env bash
# DEIMv2: fp16 engines score 0.22 (M) / 0.00 (L) on val. Rebuild with norm layers in fp32.
set -uo pipefail
source /workspace/v_deimv2/bin/activate; cd /workspace/ffm
F=/workspace/trt/fdet/deimv2; R=/workspace/pinned/deimv2_fp32norm; mkdir -p $R
for s in m l; do
  python -c "
import sys; sys.path.insert(0,'.')
from common.trt_gen import build
build('$F/$s.onnx', '$R/deimv2_$s.plan', fp32_ops=('norm','Norm','ReduceMean','Pow'),
      static_profiles=[{'images':(1,3,640,640),'orig_target_sizes':(1,2)}])" > $R/build_$s.log 2>&1 &
done
wait
for s in m l; do
  env OMP_NUM_THREADS=8 taskset -c 0-9 python models/deimv2/e2e_trt.py --onnx $F/$s.onnx --name deimv2_$s --out $R > $R/e2e_$s.log 2>&1
  echo "e2e $s exit $?"
done
echo DEIMFIXDONE
