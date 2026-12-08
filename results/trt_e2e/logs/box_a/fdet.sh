#!/usr/bin/env bash
# Foundation-detector end-to-end timings on the timing box, one venv per model.
export HF_TOKEN="$(cat /root/.hf_token)"
cd /workspace/ffm
R=/workspace/trt/fdet; mkdir -p $R
env_for() { [ -d /workspace/v_$1 ] || python -m venv --system-site-packages /workspace/v_$1; source /workspace/v_$1/bin/activate; export PATH=/workspace/v_$1/bin:$PATH; }
snap() { python3 -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='$2')"; }
step() { echo "=== $1 start $(date -u +%T)"; ( set -eo pipefail; "$1" ) > $R/$1.log 2>&1; echo "=== $1 exit $? $(date -u +%T)"; }

yolo() {
  env_for yoloe
  bash models/yoloe/trt/t4_run.sh
  snap ortizeg/ffm-yolo26m-yolo26m_1280_s0 /workspace/ckpt_y26
  W=$(find /workspace/ckpt_y26 -name best.pt | head -1)
  python3 -c "
from ultralytics import YOLO; import shutil
p=YOLO('$W').export(format='onnx', imgsz=1280, opset=17, simplify=True, dynamic=False)
shutil.copy(p,'/workspace/trt/yolo26m_1280_s0.onnx')"
  cd models/yoloe/trt && python3 trt_eval.py --onnx /workspace/trt/yolo26m_1280_s0.onnx --imgsz 1280 --kind topk --out-dir /workspace/trt
}
llmdet_one() { # repo tag hw
  env_for llmdet
  pip install -q transformers==4.57.1 kernels==0.10.5 pycocotools scipy huggingface_hub onnx==1.16.2 \
    onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 polygraphy onnx-graphsurgeon 2>&1 | tail -2
  snap $1 /workspace/ckpt_$2; mkdir -p $R/$2
  export LLMDET_HW=$3
  python models/llmdet/trt/export_onnx.py --ckpt /workspace/ckpt_$2 --out $R/$2/llmdet.onnx --device cpu --static --msda-plugin
  (cd $R/$2 && polygraphy surgeon sanitize llmdet.onnx --fold-constants --num-passes 4 -o llmdet_folded.onnx)
  python models/llmdet/trt/run_trt.py --onnx $R/$2/llmdet_folded.onnx --tag $2 --outdir $R/$2 --steps build,valid,e2e
}
llmdet_native() { llmdet_one ortizeg/ffm-llmdet-peft llmdet_native 750,1333; }
llmdet_640() { llmdet_one ortizeg/ffm-llmdet-peft_640_s0 llmdet_640 360,640; }
mmgd_one() { # repo tag
  env_for mmgd
  pip install -q transformers==4.57.3 scipy pycocotools onnx==1.16.2 tensorrt-cu12==10.3.0 2>&1 | tail -2
  snap $1 /workspace/ckpt_$2; mkdir -p $R/$2; cd models/mmgdino/trt
  python3 export_onnx.py --ckpt /workspace/ckpt_$2 --out $R/$2/m.onnx --msda plugin --export-device cpu --no-sim
  python3 trt_eval.py $R/$2/m.onnx --engine $R/$2/m.engine --valid-out $R/$2/valid.json --e2e-out $R/$2/e2e.json --name "MM-Grounding-DINO-B $2, TensorRT fp16"
}
mmgd_native() { mmgd_one ortizeg/ffm-mmgdino-peft mmgd_native; }
mmgd_640() { export MMGD_MAX_SIZE=640; mmgd_one ortizeg/ffm-mmgdino-peft_640_s0 mmgd_640; }
owlv2() { env_for owl; bash models/owlv2/trt/t4_run.sh full; }
sam3() {
  [ -d /workspace/v_sam ] || python -m venv /workspace/v_sam
  source /workspace/v_sam/bin/activate; export PATH=/workspace/v_sam/bin:$PATH
  pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -2
  bash models/sam3/setup_box.sh
  pip install -q onnx==1.16.2 onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 polygraphy onnx-graphsurgeon pillow "numpy<2" huggingface_hub 2>&1 | tail -2
  mkdir -p $R/sam3
  python3 -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-sam3-full','best.pt'),'$R/sam3/best.pt')"
  cd models/sam3
  python3 trt/export_onnx.py --ckpt $R/sam3/best.pt --out $R/sam3/raw.onnx --attn-out-3d
  python3 trt/fold_if.py $R/sam3/raw.onnx $R/sam3/sam3.onnx
  cd /workspace/ffm && python3 models/sam3/trt/trt_run.py --onnx $R/sam3/sam3.onnx --tag fp16 --outdir $R/sam3
}
deimv2() {
  env_for deimv2
  bash models/deimv2/setup_box.sh
  pip install -q onnx==1.16.2 onnxsim==0.4.36 tensorrt-cu12==10.3.0 2>&1 | tail -2
  mkdir -p $R/deimv2; cd $R/deimv2
  python3 -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-deimv2-full','best_stg1.pth'),'m.pth'); shutil.copy(d('ortizeg/ffm-deimv2-l_full','best_stg2.pth'),'l.pth')"
  C=/workspace/DEIMv2/configs/deimv2
  cd /workspace/DEIMv2
  sed 's/data = torch.rand(32, 3/data = torch.rand(1, 3/' tools/deployment/export_onnx.py > tools/deployment/export_onnx_b1.py
  python3 tools/deployment/export_onnx_b1.py -c $C/deimv2_m_bball_full.yml -r $R/deimv2/m.pth --check --simplify
  python3 /workspace/ffm/models/deimv2/export_onnx_fixedrope.py -c $C/deimv2_l_bball_full.yml -r $R/deimv2/l.pth --check --simplify
  cd /workspace/ffm
  python3 models/deimv2/e2e_trt.py --onnx $R/deimv2/m.onnx --name deimv2_m --out $R/deimv2
  python3 models/deimv2/e2e_trt.py --onnx $R/deimv2/l.onnx --name deimv2_l --out $R/deimv2
}
for s in ${@:-yolo llmdet_native llmdet_640 mmgd_native mmgd_640 owlv2 sam3 deimv2}; do step $s; done
echo ALLDONE
