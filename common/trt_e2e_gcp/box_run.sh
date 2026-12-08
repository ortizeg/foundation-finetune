#!/usr/bin/env bash
# On a GCP T4 VM (n1-standard-8, dedicated, on demand). Usage: box_run.sh <shard index>
# Pulls the bundle from GCS, builds a venv, times the shard with common/det_e2e.py
# (pre / engine / post stages). Anchor row (yolo26m_640_pub) runs first on every VM.
set -uo pipefail
I=${1:?shard}
W=/workspace; mkdir -p $W; cd $W
[ -d $W/det ] || { gcloud storage cp gs://deep-ego-model-training/ffm-tmp/e2e_gcp/e2e_bundle.tgz . && tar -xzf e2e_bundle.tgz; }
find $W -name '._*' -delete 2>/dev/null
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm --format=csv,noheader
if [ ! -f $W/v311/bin/activate ]; then
  rm -rf $W/v311
  command -v uv > /dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1; }
  export PATH=$HOME/.local/bin:$PATH
  uv venv --seed --python 3.11 $W/v311
  . $W/v311/bin/activate
  pip install -q --upgrade pip
  pip install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -1
  printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pin.txt
  pip install -q -c /tmp/pin.txt "numpy<2" "onnxruntime==1.23.2" "pydantic>=2" loguru "supervision==0.29.1" \
    pycocotools orjson pyyaml httpx hydra-core tqdm matplotlib huggingface_hub onnx \
    tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 2>&1 | tail -2
fi
. $W/v311/bin/activate
pip uninstall -y -q opencv-python opencv-python-headless 2>/dev/null
pip install -q --no-deps opencv-python-headless==4.10.0.84 2>&1 | tail -1
python -c "import cv2, onnxruntime, tensorrt, torch, supervision, pydantic, loguru; print('deps ok', tensorrt.__version__, torch.cuda.is_available())" || { echo DEPS_FAILED; exit 1; }
if [ ! -f $W/det/onnx/deimm_640_e1_lr2.onnx ] && [ -f /root/.hf_token ]; then
  HF_TOKEN=$(cat /root/.hf_token) python -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-deimm-e1_lr2','deimm_e1_lr2_640.onnx'),'$W/det/onnx/deimm_640_e1_lr2.onnx')"
fi
cat /sys/fs/cgroup/cpu.max 2>/dev/null; lscpu | grep -E "Model name|^CPU\(s\)"
mkdir -p $W/out
PYTHONPATH=$W/ode_src python $W/ffm/common/det_e2e.py $W/shard$I.json --out $W/out --data $W/data/merged5 > $W/out/run.log 2>&1
grep -v "libprotobuf\|DEBUG\|INFO\|^\[" $W/out/run.log | tail -40
echo SHARDDONE
