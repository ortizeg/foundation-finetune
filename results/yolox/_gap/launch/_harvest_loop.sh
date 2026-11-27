#!/usr/bin/env bash
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
while pgrep -f "_fire[45].sh|launch_gap.sh" >/dev/null || ls vast/instances/ffm-yolox-gap_*.env >/dev/null 2>&1; do
  ls vast/instances/ffm-yolox-gap_*.env >/dev/null 2>&1 && bash models/yolox/gap/autoharvest.sh gap_ | grep -v "ALL DONE"
  sleep 60
done
echo "ALL DONE (launcher finished, no boxes left)"
