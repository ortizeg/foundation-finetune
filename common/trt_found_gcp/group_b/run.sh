#!/usr/bin/env bash
# Group B on a GCP T4 VM, inside pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel (via /workspace/fdock.sh):
# MM-Grounding-DINO native + @640, OWLv2, SAM 3, DEIMv2-M (fp32 norm layers). Same flows as the
# vast run (common/trt_e2e_box/fdet.sh, deimfix.sh), M only for DEIMv2.
#   nohup /workspace/fdock.sh "bash /workspace/group_b.sh [steps]" > /workspace/group_b.log 2>&1 &
export HF_TOKEN="$(cat /root/.hf_token)"
cd /workspace/ffm
R=/workspace/trt/fdet; mkdir -p $R
env_for() { [ -d /workspace/v_$1 ] || python -m venv --system-site-packages /workspace/v_$1; source /workspace/v_$1/bin/activate; export PATH=/workspace/v_$1/bin:$PATH; }
snap() { python3 -c "from huggingface_hub import snapshot_download as s; s('$1', local_dir='$2')"; }
need_git() { command -v git > /dev/null || { apt-get update -q > /dev/null 2>&1; DEBIAN_FRONTEND=noninteractive apt-get install -y -q git > /dev/null 2>&1; }; }
step() { echo "=== $1 start $(date -u +%T)"; ( set -eo pipefail; "$1" ) > $R/$1.log 2>&1; echo "=== $1 exit $? $(date -u +%T)"; }

mmgd_one() { # repo tag
  env_for mmgd
  pip install -q transformers==4.57.3 scipy pycocotools onnx==1.16.2 tensorrt-cu12==10.3.0 2>&1 | tail -2
  snap $1 /workspace/ckpt_$2; mkdir -p $R/$2; cd models/mmgdino/trt
  python3 export_onnx.py --ckpt /workspace/ckpt_$2 --out $R/$2/m.onnx --msda plugin --export-device cpu --no-sim
  python3 trt_eval.py $R/$2/m.onnx --engine $R/$2/m.engine --valid-out $R/$2/valid.json --e2e-out $R/$2/e2e.json --name "MM-Grounding-DINO-B $2, TensorRT fp16"
}
mmgd_native() { unset MMGD_MAX_SIZE; mmgd_one ortizeg/ffm-mmgdino-peft mmgd_native; }
mmgd_640() { export MMGD_MAX_SIZE=640; mmgd_one ortizeg/ffm-mmgdino-peft_640_s0 mmgd_640; }
owlv2() { env_for owl; pip install -q tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 2>&1 | tail -1; bash models/owlv2/trt/t4_run.sh full; }
sam3() {
  need_git
  [ -d /workspace/v_sam ] || python -m venv /workspace/v_sam
  source /workspace/v_sam/bin/activate; export PATH=/workspace/v_sam/bin:$PATH
  pip install -q torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126 2>&1 | tail -2
  bash models/sam3/setup_box.sh
  pip install -q onnx==1.16.2 onnxruntime-gpu==1.20.2 tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 polygraphy onnx-graphsurgeon pillow "numpy<2" huggingface_hub 2>&1 | tail -2
  mkdir -p $R/sam3
  python3 -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-sam3-full','best.pt'),'$R/sam3/best.pt')"
  cd models/sam3
  python3 trt/export_onnx.py --ckpt $R/sam3/best.pt --out $R/sam3/raw.onnx --attn-out-3d
  python3 trt/fold_if.py $R/sam3/raw.onnx $R/sam3/sam3.onnx
  cd /workspace/ffm && python3 models/sam3/trt/trt_run.py --onnx $R/sam3/sam3.onnx --tag fp16 --outdir $R/sam3
}
deimv2_m() {
  need_git
  env_for deimv2
  bash models/deimv2/setup_box.sh
  pip install -q onnx==1.16.2 onnxsim==0.4.36 tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 2>&1 | tail -2
  mkdir -p $R/deimv2; cd $R/deimv2
  python3 -c "
from huggingface_hub import hf_hub_download as d; import shutil
shutil.copy(d('ortizeg/ffm-deimv2-full','best_stg1.pth'),'m.pth')"
  C=/workspace/DEIMv2/configs/deimv2
  cd /workspace/DEIMv2
  sed 's/data = torch.rand(32, 3/data = torch.rand(1, 3/' tools/deployment/export_onnx.py > tools/deployment/export_onnx_b1.py
  python3 tools/deployment/export_onnx_b1.py -c $C/deimv2_m_bball_full.yml -r $R/deimv2/m.pth --check --simplify
  cd /workspace/ffm
  # the plain fp16 build scores 0.217 on val: pin norm / ReduceMean / Pow layers to fp32 (0.687)
  python -c "
import sys; sys.path.insert(0,'.')
from common.trt_gen import build
build('$R/deimv2/m.onnx', '$R/deimv2/deimv2_m.plan', fp32_ops=('norm','Norm','ReduceMean','Pow'),
      static_profiles=[{'images':(1,3,640,640),'orig_target_sizes':(1,2)}])"
  python3 models/deimv2/e2e_trt.py --onnx $R/deimv2/m.onnx --name deimv2_m --out $R/deimv2
}
for s in ${@:-mmgd_native mmgd_640 owlv2 sam3 deimv2_m}; do step $s; done
echo ALLDONE
