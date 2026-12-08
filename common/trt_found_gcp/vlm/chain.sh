#!/usr/bin/env bash
# Inside the vast image (via /workspace/fdock.sh): Florence-2, PaliGemma 2 (448, 896), SmolVLM2
# TensorRT builds, val dumps and latency, one step at a time. Usage: chain.sh <step> [<step>...]
# Steps: florence pg448 smol pg896. Outputs under /workspace/trt_found/<name>/; done markers
# make a step restartable.
set -uo pipefail
export HF_TOKEN="$(cat /root/.hf_token)" HF_HOME=/workspace/hf_cache TOKENIZERS_PARALLELISM=false
R=/workspace/trt_found; mkdir -p $R /workspace/ckpt
cd /workspace/ffm
TRTPIP="tensorrt-cu12==10.3.0 tensorrt-cu12-bindings==10.3.0 tensorrt-cu12-libs==10.3.0"
snap() { python -c "
import os,sys
from huggingface_hub import snapshot_download as s
kw=dict(local_dir=sys.argv[2], token=os.environ['HF_TOKEN'])
if len(sys.argv)>3: kw['revision']=sys.argv[3]; kw['ignore_patterns']=['onnx/*']
s(sys.argv[1], **kw)" "$@"; }
say() { echo "=== $1 $(date -u +%T)"; }
mk() { [ -f "$1" ]; }  # marker present?

florence() {
  [ -d /workspace/vf ] || python -m venv --system-site-packages /workspace/vf
  . /workspace/vf/bin/activate
  pip install -q "transformers==4.49.0" "peft==0.14.0" "accelerate==1.3.0" timm einops loguru pycocotools \
    safetensors "huggingface_hub<0.30" sentencepiece $TRTPIP onnx==1.16.2 onnxruntime==1.20.1 2>&1 | tail -2
  mk /workspace/ckpt/florence2/model.safetensors || snap ortizeg/ffm-florence2-full /workspace/ckpt/florence2
  T=$R/florence2; mkdir -p $T
  mk $T/encoder.onnx || python models/florence2/trt/export_onnx.py --ckpt /workspace/ckpt/florence2 --out $T 2>&1 | grep -v "Warn\|^ *if\|assert" | tail -5
  mk $T/encoder.plan || python common/trt_gen.py $T/encoder.onnx $T/encoder.plan 2>&1 | grep "\[E\]\|built"
  mk $T/decoder.plan || python common/trt_gen.py $T/decoder.onnx $T/decoder.plan 2>&1 | grep "\[E\]\|built"
  say florence-run
  python models/florence2/trt/run_trt.py --ckpt /workspace/ckpt/florence2 --engines $T --out $T/out --parity 0 > $T/run.log 2>&1
  tail -3 $T/run.log | cut -c1-400; say florence-done
}

pgvenv() {
  if [ ! -f /workspace/vp/bin/activate ]; then
    python -m venv /workspace/vp; . /workspace/vp/bin/activate
    pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -1
    pip install -q transformers==4.51.3 peft==0.15.2 accelerate==1.6.0 onnx==1.16.2 pillow sentencepiece \
      "numpy<2.3" pycocotools huggingface_hub safetensors $TRTPIP 2>&1 | tail -2
  fi
  . /workspace/vp/bin/activate
}

pg_one() { # size base adapter-name adapter-repo prompt cache
  local n=$1 base=$2 ad=$3 repo=$4 P=$5 L=$6
  T=$R/pg$n; mkdir -p $T
  mk /workspace/ckpt/$ad/adapter_config.json || snap $repo /workspace/ckpt/$ad
  local A="--base $base --adapter /workspace/ckpt/$ad"
  mk $T/vision/vision.onnx || python models/paligemma2/trt/export_onnx.py $A --out $T --part vision 2>&1 | grep -v -i "warn\|^ *if\|assert\|Loading" | tail -4
  mk $T/text/text.onnx || python models/paligemma2/trt/export_onnx.py $A --out $T --part text 2>&1 | grep -v -i "warn\|^ *if\|assert\|Loading" | tail -4
  mk $T/vision.plan || python common/trt_gen.py $T/vision/vision.onnx $T/vision.plan 2>&1 | grep "\[E\]\|built"
  mk $T/text.plan || python common/trt_gen.py $T/text/text.onnx $T/text.plan $(bash models/decoder_only_profiles.sh paligemma $P $L) 2>&1 | grep "\[E\]\|built"
  say pg$n-val
  mk $T/out/valid_calls.json || python models/paligemma2/trt/run_trt.py $A --engines $T --out $T/out --mode val > $T/val.log 2>&1
  tail -2 $T/val.log | cut -c1-300
}
pg_lat() { # n base ad
  T=$R/pg$1; say pg$1-latency
  python models/paligemma2/trt/run_trt.py --base $2 --adapter /workspace/ckpt/$3 --engines $T --out $T/out --mode latency --passes 1 --warmup 3 \
    --name "PaliGemma 2 3B-$1 (peft), TensorRT" > $T/latency.log 2>&1; tail -1 $T/latency.log | cut -c1-500
}
pg_base448() { python -c "
import os
from huggingface_hub import snapshot_download as s
print(s('google/paligemma2-3b-pt-448', token=os.environ['HF_TOKEN']))" | tail -1; }

pg448() {
  pgvenv; B=$(pg_base448)
  pg_one 448 $B pg_peft448 ortizeg/ffm-paligemma2-peft 1036 1356
  [ "${PG_VALONLY:-0}" = 1 ] || pg_lat 448 $B pg_peft448
  say pg448-done
}

pg896() {
  pgvenv
  mk /workspace/ckpt/pg896/config.json || snap google/paligemma2-3b-pt-896 /workspace/ckpt/pg896
  pg_one 896 /workspace/ckpt/pg896 pg_peft896 ortizeg/ffm-paligemma2-peft_896 4108 4428
  [ "${PG_VALONLY:-0}" = 1 ] || pg_lat 896 /workspace/ckpt/pg896 pg_peft896
  say pg896-done
}

smol() {
  if [ ! -f /workspace/vs/bin/activate ]; then
    python -m venv /workspace/vs; . /workspace/vs/bin/activate
    pip install -q torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -1
    pip install -q transformers==5.2.0 peft==0.18.1 num2words onnx==1.16.2 pillow "numpy<2.3" $TRTPIP pycocotools 2>&1 | tail -2
  fi
  . /workspace/vs/bin/activate
  mk /workspace/ckpt/smol_base/config.json || snap HuggingFaceTB/SmolVLM2-2.2B-Instruct /workspace/ckpt/smol_base be92141c8d0ceb98596a923c308ac2bbb4a7c466
  mk /workspace/ckpt/smol_peft/adapter_config.json || snap ortizeg/ffm-smolvlm2-peft /workspace/ckpt/smol_peft
  T=$R/smol; mkdir -p $T; A="--base /workspace/ckpt/smol_base --adapter /workspace/ckpt/smol_peft"
  mk $T/vision/vision.onnx || python models/smolvlm2/trt/export_onnx.py $A --out $T --part vision 2>&1 | grep -v -i "warn\|^ *if\|assert\|Loading" | tail -4
  mk $T/text/text.onnx || python models/smolvlm2/trt/export_onnx.py $A --out $T --part text 2>&1 | grep -v -i "warn\|^ *if\|assert\|Loading" | tail -4
  mk $T/vision.plan || python common/trt_gen.py $T/vision/vision.onnx $T/vision.plan 2>&1 | grep "\[E\]\|built"
  mk $T/text.plan || python common/trt_gen.py $T/text/text.onnx $T/text.plan $(bash models/decoder_only_profiles.sh smolvlm 1157 2181) 2>&1 | grep "\[E\]\|built"
  RR="python models/smolvlm2/trt/run_trt.py $A --engines $T --out $T/out"
  say smol-val; mk $T/out/valid_calls.json || $RR --mode val > $T/val.log 2>&1; tail -2 $T/val.log | cut -c1-300
  mk $T/out/parity.json || $RR --mode parity --limit 5 > $T/parity.log 2>&1
  say smol-latency; $RR --mode latency --passes 1 --warmup 3 > $T/latency.log 2>&1; tail -1 $T/latency.log | cut -c1-500
  say smol-done
}

for s in "$@"; do $s; done
echo CHAINDONE
