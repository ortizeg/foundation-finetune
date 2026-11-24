#!/usr/bin/env bash
# E5 (round2.md): T4 TensorRT fp16 + MSDA plugin at the 640 input (MMGD_MAX_SIZE=640 ->
# 1920x1080 at 640x360), on ortizeg/ffm-mmgdino-peft_640_s0. Same path as t4_run3.sh's fp16
# plugin engine: export (+ PyTorch fp32 ref valid at the engine input), fp16 engine valid dump +
# e2e, GPU-compute timing (trt_time_plugin.py, 2 runs; a 3rd if they differ by >10%).
#   nohup bash t4_run_e5.sh > /workspace/trt/run_e5.log 2>&1 &
set -uo pipefail
export MMGD_MAX_SIZE=640
HERE="$(cd "$(dirname "$0")" && pwd)"
O=/workspace/trt
mkdir -p $O
pip install -q transformers==4.57.3 scipy pycocotools onnx==1.16.2 tensorrt-cu12==10.3.0 2>&1 | tail -2
export HF_TOKEN="$(cat /root/.hf_token)"
[ -d $O/ckpt ] || python3 -c "from huggingface_hub import snapshot_download as s; print(s('ortizeg/ffm-mmgdino-peft_640_s0', local_dir='$O/ckpt'))"
cd "$HERE"
python3 -c "from deploy import H, W; print('ENGINE INPUT', H, W)"
python3 export_onnx.py --ckpt $O/ckpt --out $O/mmgdino_msda_640.onnx --msda plugin --export-device cpu --no-sim \
  --ref-valid $O/pt_fp32_640_valid.json || { echo EXPORTFAIL; exit 1; }
echo EXPORTDONE
python3 trt_eval.py $O/mmgdino_msda_640.onnx --engine $O/msda_fp16_640.engine --valid-out $O/trt_msda_fp16_640_valid.json \
  --e2e-out $O/e2e_msda_fp16_640.json --name "MM-Grounding-DINO Swin-B (peft_640_s0), TensorRT fp16, MSDA plugin, 640x360" || echo EVALFAIL
echo EVALDONE
python3 trt_time_plugin.py $O/mmgdino_msda_640.onnx --shape pixel_values:1x3x360x640 --runs 3 --out $O/trt_time_msda_fp16_640.json || echo TIMEFAIL
echo T4DONE_E5
