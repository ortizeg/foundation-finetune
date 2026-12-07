#!/usr/bin/env bash
# Two static profiles for a decoder-only text engine: whole prompt, one decode step.
#   decoder_only_profiles.sh <kind> <prompt tokens> <cache length>
# Prints the --profile arguments for common/trt_gen.py.
kind=$1 P=$2 L=$3
one() { # q t
  local q=$1 t=$2 n=$(($1 + $2))
  case $kind in
    qwen) echo "inputs_embeds=1x${q}x2560,deepstack=3x${q}x2560,cos=1x${q}x128,sin=1x${q}x128,cache_k=36x8x${t}x128,cache_v=36x8x${t}x128,mask=1x1x${q}x${n}" ;;
    paligemma) echo "inputs_embeds=1x${q}x2304,cos=1x${q}x256,sin=1x${q}x256,cache_k=26x4x${t}x256,cache_v=26x4x${t}x256,mask=1x1x${q}x${n},mask_sliding=1x1x${q}x${n}" ;;
    smolvlm) echo "inputs_embeds=1x${q}x2048,cos=1x${q}x64,sin=1x${q}x64,cache_k=24x32x${t}x64,cache_v=24x32x${t}x64,mask=1x1x${q}x${n}" ;;
  esac
}
# Qwen3-VL's prefill runs against the full (empty) cache; the others against one dummy slot.
if [ "$kind" = qwen ]; then prefill_cache=$L; else prefill_cache=1; fi
echo "--profile $(one 1 "$L") --profile $(one "$P" "$prefill_cache")"
