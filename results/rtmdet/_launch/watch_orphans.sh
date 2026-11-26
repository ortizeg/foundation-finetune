#!/usr/bin/env bash
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
P=(rtm_sw_e100_lr2_s640 rtm_sw_e100_lr4_s640 rtm_sw_e100_lr2_s800 rtm_sw_e100_lr4_s800 rtm_sw_e200_lr2_s640 rtm_sw_e200_lr4_s640 rtm_sw_e200_lr1_s800 rtm_sw_e200_lr2_s800)
for i in $(seq 1 300); do
  left=0
  for a in "${P[@]}"; do L=results/rtmdet/_launch/$a.log
    if grep -q "^STARTED" $L; then pkill -f "launch_arm.sh $a " 2>/dev/null
    elif grep -qE "destroying|no offer" $L; then :
    elif pgrep -f "launch_arm.sh $a " >/dev/null; then left=$((left+1)); fi
  done
  [ $left -eq 0 ] && break; sleep 10
done
for a in "${P[@]}"; do echo "$a: $(grep -E '^STARTED|destroying|no offer' results/rtmdet/_launch/$a.log || echo "launcher gone: $(tail -1 results/rtmdet/_launch/$a.log)")"; done
