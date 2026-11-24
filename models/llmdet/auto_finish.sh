#!/usr/bin/env bash
# On the box: enforce the lead's early-stop rule for one arm, then predict + push.
#   nohup bash auto_finish.sh <arm> [run_dir_suffix] [pkill pattern] [epoch cap] [min epoch] > /workspace/finish_<arm>.log 2>&1 &
# Rule: stop once val mAP has not improved for 5 consecutive epochs, or at epoch 20.
# best/ is saved at the best epoch by train.py, so killing the trainer is safe
# (the check reads history.json, which is written after any save).
set -u
ARM=$1
RUN=${2:-$ARM}
H=/workspace/runs/$RUN/history.json
cd /workspace/ffm/models/llmdet
while true; do
  if [ -f "$H" ]; then
    read -r CUR BEST <<<"$(python -c "import json;d=json.load(open('$H'));print(d['history'][-1]['epoch'],d['best_epoch'])")"
    if { [ $((CUR - BEST)) -ge 5 ] && [ "$CUR" -ge "${5:-0}" ]; } || [ "$CUR" -ge "${4:-20}" ] || grep -q "^DONE best_epoch" /workspace/$RUN.log; then
      echo "stop $RUN at epoch $CUR (best $BEST) $(date -u)"
      pkill -f "${3:-train.py --arm $ARM}" || true
      sleep 20
      break
    fi
  fi
  sleep 20
done
for S in valid test; do
  python predict.py --ckpt /workspace/runs/$RUN/best --split $S --out /workspace/runs/$RUN/$S.json ${PREDICT_ARGS:-} 2>&1 | grep -v -i warn | grep -E 'SHAPE|wrote|Error|error' | tail -3
done
python - <<EOF
from huggingface_hub import HfApi
api = HfApi(token=open('/root/.hf_token').read().strip())
repo = 'ortizeg/ffm-llmdet-$RUN'
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path='/workspace/runs/$RUN/best', repo_id=repo)
print('pushed', repo, api.repo_info(repo).private)
EOF
echo "FINISHED $RUN $(date -u)"
