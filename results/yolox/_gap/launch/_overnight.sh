#!/usr/bin/env bash
# Wait for qfl (3), noaug60_s2 and tal (3) to be harvested (cap 6 h), destroy any leftover gap box,
# then score each new arm (published vs Soft-NMS 0.3, val + test) and the per-GT score-IoU correlation.
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"; cd "$FF"
R=results/yolox; need="gap_qfl_s0 gap_qfl_s1 gap_qfl_s2 gap_noaug60_s2 gap_tal_s0 gap_tal_s1 gap_tal_s2"
end=$(( $(date +%s) + 6*3600 ))
while [ $(date +%s) -lt $end ]; do
  miss=""; for a in $need; do [ -f $R/$a/box.json ] || miss="$miss $a"; done
  [ -z "$miss" ] && break; sleep 120
done
echo "missing after wait:${miss:- none} $(date +%T)"
vastai show instances --raw 2>/dev/null | python3 -c "
import json,sys
for i in json.load(sys.stdin):
    if str(i.get('label','')).startswith('ffm-yolox-gap_'): print(i['id'], i['label'])" | while read id lab; do
  echo "LEFTOVER $lab ($id): destroying"; vastai destroy instance $id -y >/dev/null 2>&1 || echo y | vastai destroy instance $id >/dev/null
done
for g in gap_qfl gap_noaug60 gap_tal; do
  ok=1; for s in 0 1 2; do [ -f $R/${g}_s$s/box.json ] || ok=0; done
  [ $ok = 1 ] || { echo "SKIP $g (not all seeds)"; continue; }
  bash models/yolox/gap/gap_eval.sh $g 2>&1 | grep -E "^$g (valid|test)"
  (cd "../object-detection-eval_worktrees/foundation-finetune" && ~/.pixi/bin/pixi run python "$FF/models/yolox/gap/iou_corr.py" $g 2>&1 | grep -E "^(player|ball|referee|rim|number)" | sed "s/^/$g corr /")
done
echo OVERNIGHT DONE $(date +%T)
