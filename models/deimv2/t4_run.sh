#!/usr/bin/env bash
# On the T4 box: PyTorch fp16 latency (common/latency.py protocol) and TensorRT fp16
# GPU-compute latency (common/trt_time.py, trtexec-equivalent) for the selected
# DEIMv2-M and DEIMv2-L arms. Usage: bash t4_run.sh <m_arm> <l_arm>   (e.g. full full)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
M=$1; L=$2
bash "$HERE/setup_box.sh"
pip install -q onnx==1.16.2 tensorrt-cu12==10.3.0 2>&1 | tail -2
export HF_TOKEN="$(cat /root/.hf_token)"
mkdir -p /workspace/t4 && cd /workspace/t4
python3 - <<PY
from huggingface_hub import hf_hub_download
import os,shutil
t=os.environ["HF_TOKEN"]
for repo,f,dst in [("ortizeg/ffm-deimv2-$M","best_stg1.pth","m.pth"),("ortizeg/ffm-deimv2-l_$L","best_stg2.pth","l.pth")]:
    shutil.copy(hf_hub_download(repo,f,token=t),dst)
PY
C=/workspace/DEIMv2/configs/deimv2
cd "$HERE"
python3 latency.py --cfg $C/deimv2_m_bball_$M.yml --ckpt /workspace/t4/m.pth --name "DEIMv2-M ($M)" --out /workspace/t4/pt_m.json
python3 latency.py --cfg $C/deimv2_l_bball_$L.yml --ckpt /workspace/t4/l.pth --name "DEIMv2-L ($L)" --out /workspace/t4/pt_l.json
cd /workspace/DEIMv2
for v in m l; do
  arm=$M; [ $v = l ] && arm=$L
  python3 tools/deployment/export_onnx.py -c $C/deimv2_${v}_bball_$arm.yml -r /workspace/t4/$v.pth --check
  python3 /workspace/ffm/common/trt_time.py /workspace/t4/$v.onnx --shape images:1x3x640x640 \
    --shape orig_target_sizes:1x2:int64 --out /workspace/t4/trt_$v.json
done
echo T4DONE
