#!/usr/bin/env bash
# Runs INSIDE the container (fdock.sh). Qwen3-VL 4B full: export, build, val, latency. Idempotent.
set -uo pipefail
cd /workspace/ffm
T=/workspace/trt/qwen3vl; V=/workspace/vq/bin; mkdir -p $T /workspace/ckpt
log() { echo "=== $* $(date -u +%T)"; }
if [ ! -x $V/python ]; then
  log venv
  python -m venv /workspace/vq
  $V/pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | grep -v notice | tail -2
  $V/pip install -q transformers==5.23.0 tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0 \
    onnx==1.16.2 pillow "numpy<2.3" pycocotools huggingface_hub 2>&1 | grep -v notice | tail -2
fi
$V/python -c "import torch,transformers,tensorrt;print(torch.__version__,transformers.__version__,tensorrt.__version__,torch.cuda.is_available())"
if [ ! -f /workspace/ckpt/qwen3vl/.done ]; then
  log ckpt
  HF_TOKEN=$(cat /root/.hf_token) $V/python -c "
from huggingface_hub import snapshot_download as d
d('ortizeg/ffm-qwen3vl-full', local_dir='/workspace/ckpt/qwen3vl')" > /dev/null 2>&1 && touch /workspace/ckpt/qwen3vl/.done
fi
ls /workspace/ckpt/qwen3vl | head -20
[ -f $T/vision/vision.onnx ] || { log export_vision; $V/python models/qwen3vl/trt/export_onnx.py --ckpt /workspace/ckpt/qwen3vl --out $T --part vision 2>&1 | grep -v "Warn\|^ *if\|assert" | tail -8; }
[ -f $T/text/text.onnx ] || { log export_text; $V/python models/qwen3vl/trt/export_onnx.py --ckpt /workspace/ckpt/qwen3vl --out $T --part text 2>&1 | grep -v "Warn\|^ *if\|assert\|Loading" | tail -8; }
du -sh $T/*
[ -f $T/vision.plan ] || { log build_vision; $V/python common/trt_gen.py $T/vision/vision.onnx $T/vision.plan > $T/build_vision.log 2>&1; tail -2 $T/build_vision.log; }
if [ ! -f $T/text.plan ]; then
  log build_text_two_profiles
  $V/python common/trt_gen.py $T/text/text.onnx $T/text.plan $(bash models/decoder_only_profiles.sh qwen 2090 3584) > $T/build_text_static.log 2>&1
  grep "\[E\]\|built\|memory" $T/build_text_static.log | tail -5
  if [ -f $T/text.plan ]; then echo static_two_profile > $T/engine_kind.txt; else
    log build_text_flexible
    $V/python common/trt_gen.py $T/text/text.onnx $T/text.plan --dyn inputs_embeds:1x1x2560:1x2100x2560 --dyn deepstack:3x1x2560:3x2100x2560 \
      --dyn cos:1x1x128:1x2100x128 --dyn sin:1x1x128:1x2100x128 --dyn mask:1x1x1x3585:1x1x2100x5684 > $T/build_text_flex.log 2>&1
    grep "\[E\]\|built" $T/build_text_flex.log | tail -3; [ -f $T/text.plan ] && echo flexible_shape > $T/engine_kind.txt
  fi
fi
cat $T/engine_kind.txt; ls -la $T/*.plan
if [ ! -f $T/out/valid.json ]; then log val; $V/python models/qwen3vl/trt/run_trt.py --ckpt /workspace/ckpt/qwen3vl --engines $T --out $T/out --mode val > $T/val.log 2>&1; tail -3 $T/val.log; fi
log valdone
if [ ! -f $T/out/latency_trt_t4.json ] && [ ! -f $T/out/latency.json ]; then log latency; $V/python models/qwen3vl/trt/run_trt.py --ckpt /workspace/ckpt/qwen3vl --engines $T --out $T/out --mode latency > $T/latency.log 2>&1; tail -3 $T/latency.log; fi
log ALLDONE
