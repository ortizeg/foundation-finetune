#!/usr/bin/env bash
# Every 30 min: copy latest/best checkpoints + train log of the Objects365 run from the H200 box to the Mac (atomic rename).
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"; D="$FF/results/yolox/${RUN:-o365_m_e20}"
source "$FF/vast/instances/ffm-o365-h200.env"
while true; do
  for f in latest_ckpt.pth best_ckpt.pth train_log.txt; do
    scp -q -P $SSH_PORT -o StrictHostKeyChecking=no -o LogLevel=ERROR -o ConnectTimeout=30 \
      "root@$SSH_HOST:/workspace/YOLOX/YOLOX_outputs/${RUN:-o365_m_e20}/$f" "$D/$f.part" 2>/dev/null && mv "$D/$f.part" "$D/$f"
  done
  echo "$(date -u +%FT%TZ) pulled: $(ls -la "$D" | grep -c pth) ckpts" >> "$D/pull.log"
  sleep 1800
done
