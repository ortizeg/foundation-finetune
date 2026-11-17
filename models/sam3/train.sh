#!/usr/bin/env bash
# Launch one arm with upstream's trainer (run under nohup on the box).
#   bash models/sam3/train.sh <peft|mid|full> [epochs=20] [patience=5] [batch=2] [workers=8]
set -euo pipefail
ARM=${1:?arm}; EPOCHS=${2:-20}; PATIENCE=${3:-5}; BS=${4:-2}; WORKERS=${5:-8}
HERE=/workspace/ffm/models/sam3
BPE=$(python -c "import sam3,os;print(os.path.join(os.path.dirname(sam3.__file__),'assets','bpe_simple_vocab_16e6.txt.gz'))")
mkdir -p /workspace/sam3/sam3/train/configs/ffm
CFG=/workspace/sam3/sam3/train/configs/ffm/sam3_ffm_${ARM}.yaml
sed -e "s|__ARM__|${ARM}|g" -e "s|__BPE__|${BPE}|g" -e "s|__EPOCHS__|${EPOCHS}|g" \
    -e "s|__PATIENCE__|${PATIENCE}|g" -e "s|__BS__|${BS}|g" -e "s|__WORKERS__|${WORKERS}|g" \
    "$HERE/configs/sam3_ffm.yaml" > "$CFG"
grep -q "__" "$CFG" && { echo "unfilled placeholder in $CFG"; grep -n "__" "$CFG"; exit 1; } || true
cd /workspace/sam3
export PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"
exec python sam3/train/train.py -c "configs/ffm/sam3_ffm_${ARM}.yaml" --use-cluster 0 --num-gpus 1
