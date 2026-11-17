#!/usr/bin/env bash
# Local: pull one finished arm back from its box and score it.
#   models/deimm/finish_local.sh <arm>        (box from vast/instances/ffm-deimm-r2-<arm>.env)
# Copies valid/test dumps, selection.json, epoch_log.jsonl, train log tail, train time and the
# ONNX export into results/deimm/<arm>/, then scores with common/score.sh. Then run make_meta.py.
set -euo pipefail
ARM=${1:?arm}
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
source "$REPO/vast/instances/ffm-deimm-r2-$ARM.env"
D="$REPO/results/deimm/$ARM"; mkdir -p "$D"
R="root@$SSH_HOST"
OPT=(-o StrictHostKeyChecking=no -o ConnectTimeout=20)
ssh -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -p "$SSH_PORT" "$R" "grep -q 'FINISHED $ARM' /workspace/finish.log" || { echo "not finished: $ARM"; exit 1; }
for f in valid.json test.json selection.json epoch_log.jsonl; do
  scp -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -P "$SSH_PORT" "$R:/workspace/out/$ARM/$f" "$D/$f"
done
scp -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -P "$SSH_PORT" "$R:/workspace/train_time_$ARM.txt" "$D/train_time.txt"
ssh -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -p "$SSH_PORT" "$R" "tail -c 20000 /workspace/train_$ARM.log" > "$D/train.log"
ssh -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -p "$SSH_PORT" "$R" "nvidia-smi --query-gpu=name --format=csv,noheader" > "$D/gpu.txt"
mkdir -p "$REPO/models/deimm/onnx"
scp -i "$HOME/.ssh/id_rsa" "${OPT[@]}" -P "$SSH_PORT" "$R:/workspace/hf/$ARM/*.onnx" "$REPO/models/deimm/onnx/" || echo "no onnx for $ARM"
bash "$REPO/common/score.sh" "$D/valid.json" valid "$D/valid_metrics.json"
bash "$REPO/common/score.sh" "$D/test.json" test "$D/test_metrics.json"
echo "pulled+scored $ARM"
