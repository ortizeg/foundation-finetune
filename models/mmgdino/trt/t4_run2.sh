#!/usr/bin/env bash
# Second pass (after t4_run.sh): GridSample engine was slow (Myelin lowers GridSample to
# element gathers, ~55 ms per encoder layer) and lost ~1 pt val mAP in fp16. Export the
# gather-based deformable attention variant, evaluate it in fp16 and with norm/softmax/reduce
# layers pinned to fp32, then time the fp16 one with common/trt_time.py.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
FFM="$(cd "$HERE/../../.." && pwd)"
O=/workspace/trt
cd "$HERE"
python3 export_onnx.py --ckpt $O/ckpt --out $O/mmgdino_gather.onnx --msda gather --export-device cpu --no-sim || { echo EXPORTFAIL; exit 1; }
echo EXPORT2DONE
python3 trt_eval.py $O/mmgdino_gather.onnx --engine $O/gather_fp16.engine --valid-out $O/trt_gather_fp16_valid.json \
  --e2e-out $O/e2e_gather_fp16.json --name "MM-Grounding-DINO Swin-B (peft), TensorRT fp16, gather MSDA" || echo EVAL2FAIL
echo EVAL2DONE
python3 trt_eval.py $O/mmgdino_gather.onnx --engine $O/gather_mixed.engine --fp32-layers norm,softmax,reduce \
  --valid-out $O/trt_gather_mixed_valid.json --e2e-out $O/e2e_gather_mixed.json \
  --name "MM-Grounding-DINO Swin-B (peft), TensorRT fp16 + fp32 norm/softmax/reduce, gather MSDA" || echo EVAL3FAIL
echo EVAL3DONE
python3 profile_layers.py $O/gather_fp16.engine --out $O/profile_gather_fp16.json || true
python3 profile_layers.py $O/gather_mixed.engine --out $O/profile_gather_mixed.json || true
python3 "$FFM/common/trt_time.py" $O/mmgdino_gather.onnx --shape pixel_values:1x3x800x1422 --out $O/trt_time_gather_fp16.json || echo TIME2FAIL
echo T4DONE2
