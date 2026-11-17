#!/usr/bin/env bash
# T4 measurements after t4_run.sh set the box up and pulled m.pth / l.pth from HF.
# Upstream export_onnx.py traces with a batch-32 dummy, which the T4 host OOM-kills on CPU;
# export_onnx_b1.py is the same script with the dummy batch set to 1 (dynamic N axis kept).
set -uo pipefail
M=$1; L=$2
C=/workspace/DEIMv2/configs/deimv2
cd /workspace/ffm/models/deimv2
python3 latency.py --cfg $C/deimv2_m_bball_$M.yml --ckpt /workspace/t4/m.pth --name "DEIMv2-M ($M)" --out /workspace/t4/pt_m.json
python3 latency.py --cfg $C/deimv2_l_bball_$L.yml --ckpt /workspace/t4/l.pth --name "DEIMv2-L ($L)" --out /workspace/t4/pt_l.json
cd /workspace/DEIMv2
sed 's/data = torch.rand(32, 3/data = torch.rand(1, 3/' tools/deployment/export_onnx.py > tools/deployment/export_onnx_b1.py
for v in m l; do
  arm=$M; [ $v = l ] && arm=$L
  python3 tools/deployment/export_onnx_b1.py -c $C/deimv2_${v}_bball_$arm.yml -r /workspace/t4/$v.pth --check
  python3 /workspace/ffm/common/trt_time.py /workspace/t4/$v.onnx --shape images:1x3x640x640 \
    --shape orig_target_sizes:1x2:int64 --out /workspace/t4/trt_$v.json
done
echo T4DONE
