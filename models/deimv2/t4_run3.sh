#!/usr/bin/env bash
# TRT part, redone: the un-simplified ONNX left TRT 10.3's builder CPU-bound for >12 min with
# the GPU idle (killed). Upstream's documented export uses --check --simplify (onnxsim), so
# export that way (batch-1 trace, see t4_run2.sh) and build/time with common/trt_time.py.
set -uo pipefail
M=$1; L=$2
C=/workspace/DEIMv2/configs/deimv2
cd /workspace/DEIMv2
[ -f tools/deployment/export_onnx_b1.py ] || sed 's/data = torch.rand(32, 3/data = torch.rand(1, 3/' tools/deployment/export_onnx.py > tools/deployment/export_onnx_b1.py
for v in m l; do
  arm=$M; [ $v = l ] && arm=$L
  python3 tools/deployment/export_onnx_b1.py -c $C/deimv2_${v}_bball_$arm.yml -r /workspace/t4/$v.pth --check --simplify
  python3 /workspace/ffm/common/trt_time.py /workspace/t4/$v.onnx --shape images:1x3x640x640 \
    --shape orig_target_sizes:1x2:int64 --out /workspace/t4/trt_$v.json
done
echo T4DONE
