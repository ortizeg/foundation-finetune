#!/usr/bin/env bash
# Third pass: deformable attention as TensorRT's fused MultiscaleDeformableAttnPlugin_TRT
# (libnvinfer_plugin, TRT 10.3 pip wheel) instead of ONNX GridSample. Export with --msda plugin,
# then fp16 (valid dump + e2e), fp16 + fp32 norm/softmax, fp16 + fp32 plugin, and GPU-compute
# timing via trt_time_plugin.py (common/trt_time.py + plugin registration), two runs.
#   nohup bash t4_run3.sh [arm] > /workspace/trt/run3.log 2>&1 &
set -uo pipefail
ARM=${1:-peft}
HERE="$(cd "$(dirname "$0")" && pwd)"
O=/workspace/trt
mkdir -p $O
pip install -q transformers==4.57.3 scipy pycocotools onnx==1.16.2 tensorrt-cu12==10.3.0 2>&1 | tail -2
export HF_TOKEN="$(cat /root/.hf_token)"
[ -d $O/ckpt ] || python3 -c "from huggingface_hub import snapshot_download as s; print(s('ortizeg/ffm-mmgdino-$ARM', local_dir='$O/ckpt'))"
python3 -c "
import tensorrt as trt
trt.init_libnvinfer_plugins(trt.Logger(), '')
print(trt.__version__, [(c.name, c.plugin_version) for c in trt.get_plugin_registry().all_creators if 'eformable' in c.name])"
cd "$HERE"
python3 export_onnx.py --ckpt $O/ckpt --out $O/mmgdino_msda.onnx --msda plugin --export-device cpu --no-sim || { echo EXPORTFAIL; exit 1; }
echo EXPORTDONE
python3 trt_eval.py $O/mmgdino_msda.onnx --engine $O/msda_fp16.engine --valid-out $O/trt_msda_fp16_valid.json \
  --e2e-out $O/e2e_msda_fp16.json --name "MM-Grounding-DINO Swin-B (peft), TensorRT fp16, MSDA plugin" || echo EVALFAIL
echo EVALDONE
python3 trt_time_plugin.py $O/mmgdino_msda.onnx --shape pixel_values:1x3x800x1422 --out $O/trt_time_msda_fp16.json || echo TIMEFAIL
echo TIMEDONE
python3 trt_eval.py $O/mmgdino_msda.onnx --engine $O/msda_mixed.engine --fp32-layers norm,softmax \
  --valid-out $O/trt_msda_mixed_valid.json --e2e-out $O/e2e_msda_mixed.json \
  --name "MM-Grounding-DINO Swin-B (peft), TensorRT fp16 + fp32 norm/softmax, MSDA plugin" || echo EVAL2FAIL
echo EVAL2DONE
python3 trt_eval.py $O/mmgdino_msda.onnx --engine $O/msda_plugfp32.engine --fp32-layers plugin \
  --valid-out $O/trt_msda_plugfp32_valid.json --e2e-out $O/e2e_msda_plugfp32.json \
  --name "MM-Grounding-DINO Swin-B (peft), TensorRT fp16 + fp32 MSDA plugin" || echo EVAL3FAIL
echo EVAL3DONE
python3 profile_layers.py $O/msda_fp16.engine --out $O/profile_msda_fp16.json || true
echo T4DONE3
