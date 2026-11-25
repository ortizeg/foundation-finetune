#!/usr/bin/env bash
# Local: for each gap arm, fetch its ONNX from private HF, dump raw candidates (no flip) for valid + test,
# and score published NMS vs Soft-NMS 0.3 per seed group.   models/yolox/gap/gap_eval.sh gap_lr16 [gap_reg10 ...]
set -euo pipefail
FF="$(cd "$(dirname "$0")/../../.." && pwd)"
ODE="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/object-detection-eval"
PY="$ODE/.pixi/envs/default/bin/python"; VPY="$ODE/.pixi/envs/vlm/bin/python"
HF_TOKEN=$(zsh -ic 'printf %s "$HF_KEY"' 2>/dev/null); export HF_TOKEN
for g in "$@"; do
  arms=()
  for s in 0 1 2; do
    arm=${g}_s$s; arms+=("$arm"); D="$FF/results/yolox/_gap/dl/$arm"
    [ -n "$(ls "$D"/*.onnx 2>/dev/null)" ] || "$VPY" -c "from huggingface_hub import hf_hub_download as d; d('ortizeg/ffm-yolox-$arm','yolox_m_${arm}_640.onnx',local_dir='$D')" >/dev/null
    for sp in valid test; do
      [ -f "$FF/results/yolox/_gap/raw/${arm}_$sp.npz" ] || "$PY" "$FF/models/yolox/gap/raw_dump.py" --onnx "$D/yolox_m_${arm}_640.onnx" --size 640 --split $sp --out "$FF/results/yolox/_gap/raw/${arm}_$sp.npz" &
    done
  done
  wait
  for sp in valid test; do
    (cd "$ODE/../object-detection-eval_worktrees/foundation-finetune" && "$PY" "$FF/models/yolox/gap/post.py" --split $sp --size 640 --arms "${arms[@]}" \
      --only "nms0.45_c0.01_nocap (published)" soft0.3 --out "$FF/results/yolox/_gap/p2_${g}_$sp.json" | sed "s/^/$g $sp /")
  done
done
