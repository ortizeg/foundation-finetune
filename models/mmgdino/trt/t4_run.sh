#!/usr/bin/env bash
# On a T4 box (vast/launch.sh, pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime):
# export the deploy ONNX, build + time a TensorRT 10.3 fp16 engine (common/trt_time.py, two
# runs), dump valid with the engine, and time the end-to-end path on test.
#   nohup bash t4_run.sh [arm] > /workspace/trt/run.log 2>&1 &
set -uo pipefail
ARM=${1:-peft}
HERE="$(cd "$(dirname "$0")" && pwd)"
FFM="$(cd "$HERE/../../.." && pwd)"
O=/workspace/trt
mkdir -p $O
pip install -q transformers==4.57.3 scipy pycocotools onnx==1.16.2 onnxsim tensorrt-cu12==10.3.0 2>&1 | tail -2
export HF_TOKEN="$(cat /root/.hf_token)"
python3 -c "from huggingface_hub import snapshot_download as s; print(s('ortizeg/ffm-mmgdino-$ARM', local_dir='$O/ckpt'))"
cd "$HERE"
python3 export_onnx.py --ckpt $O/ckpt --out $O/mmgdino.onnx --ref-valid $O/pt_fp32_valid.json --export-device cpu || { echo EXPORTFAIL; exit 1; }
echo EXPORTDONE
python3 "$FFM/common/trt_time.py" $O/mmgdino.onnx --shape pixel_values:1x3x800x1422 --out $O/trt_time_fp16.json || echo TIMEFAIL
python3 trt_eval.py $O/mmgdino.onnx --engine $O/fp16.engine --valid-out $O/trt_fp16_valid.json --e2e-out $O/e2e_fp16.json || echo EVALFAIL
echo T4DONE
