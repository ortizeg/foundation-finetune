#!/usr/bin/env bash
# Inside fdock (pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel) on a GCP T4 VM: LLMDet native + @640,
# the four YOLOE / YOLO-World arms, YOLO26m @1280. Steps may be given as arguments.
export HF_TOKEN="$(cat /root/.hf_token)"
cd /workspace/ffm
R=/workspace/trt/fdet; mkdir -p $R
env_for() { [ -d /workspace/v_$1 ] || python -m venv --system-site-packages /workspace/v_$1; source /workspace/v_$1/bin/activate; export PATH=/workspace/v_$1/bin:$PATH; }
snap() { python3 -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='$2')"; }
step() { echo "=== $1 start $(date -u +%T)"; ( set -eo pipefail; "$1" ) > $R/$1.log 2>&1; echo "=== $1 exit $? $(date -u +%T)"; }

llmdet_one() { # repo tag hw
  env_for llmdet
  pip install -q transformers==4.57.1 kernels==0.10.5 pycocotools scipy huggingface_hub onnx==1.16.2 \
    onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 polygraphy onnx-graphsurgeon 2>&1 | tail -2
  snap $1 /workspace/ckpt_$2; mkdir -p $R/$2
  export LLMDET_HW=$3
  [ -f $R/$2/llmdet.onnx ] || python models/llmdet/trt/export_onnx.py --ckpt /workspace/ckpt_$2 --out $R/$2/llmdet.onnx --device cpu --static --msda-plugin
  [ -f $R/$2/llmdet_folded.onnx ] || (cd $R/$2 && polygraphy surgeon sanitize llmdet.onnx --fold-constants --num-passes 4 -o llmdet_folded.onnx)
  python models/llmdet/trt/run_trt.py --onnx $R/$2/llmdet_folded.onnx --tag $2 --outdir $R/$2 --steps build,valid,e2e
}
llmdet_native() { llmdet_one ortizeg/ffm-llmdet-peft llmdet_native 750,1333; }
llmdet_640() { llmdet_one ortizeg/ffm-llmdet-peft_640_s0 llmdet_640 360,640; }
yoloe() { env_for yoloe; pip install -q tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 2>&1 | tail -1; bash models/yoloe/trt/t4_run.sh; }
yolo26m() {
  [ -d /workspace/v_y26 ] || python -m venv --system-site-packages /workspace/v_y26
  source /workspace/v_y26/bin/activate; export PATH=/workspace/v_y26/bin:$PATH
  printf 'torch==2.5.1\ntorchvision==0.20.1\n' > /tmp/pin.txt
  pip install -q -c /tmp/pin.txt --extra-index-url https://download.pytorch.org/whl/cu124 \
    ultralytics==8.4.21 onnx==1.16.2 onnxslim onnx-graphsurgeon onnxruntime tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 huggingface_hub 2>&1 | tail -2
  pip uninstall -y -q opencv-python opencv-python-headless 2>/dev/null; pip install -q --force-reinstall --no-deps opencv-python-headless==4.10.0.84 2>&1 | tail -1
  snap ortizeg/ffm-yolo26m-yolo26m_1280_s0 /workspace/ckpt_y26
  W=$(find /workspace/ckpt_y26 -name best.pt | head -1)
  mkdir -p /workspace/trt/y26; cd /workspace/trt/y26
  python -c "
import onnx, ultralytics, shutil
from ultralytics import YOLO
print(ultralytics.__version__)
p = YOLO('$W').export(format='onnx', imgsz=1280, opset=17, simplify=True, dynamic=False)
shape = [d.dim_value for d in onnx.load(p).graph.output[0].type.tensor_type.shape.dim]
print('output', shape)
assert shape == [1, 300, 6], shape
shutil.copy(p, '/workspace/trt/y26/yolo26m_1280_s0.onnx')"
  cd /workspace/ffm/models/yoloe/trt
  python trt_eval.py --onnx /workspace/trt/y26/yolo26m_1280_s0.onnx --imgsz 1280 --kind topk --out-dir /workspace/trt/y26
}
for s in ${@:-llmdet_native llmdet_640 yoloe yolo26m}; do step $s; done
echo GROUPDONE
