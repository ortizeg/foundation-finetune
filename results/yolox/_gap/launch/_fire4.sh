#!/usr/bin/env bash
# Launch each remaining arm; the final on-box ssh hangs after printing STARTED, so once STARTED appears
# (training runs detached on the box) kill the local launcher and move on. Never retries (no duplicates).
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
export YOLOX_SRC="$PWD/results/yolox/_gap/yolox_src_8d71c7f.tgz"
for s in 0 1 2; do
  while read -r g knobs; do
    a=${g}_s$s; L=results/yolox/_gap/launch/$a.log
    [ "$a" = gap_qiou_s0 ] && continue
    echo "LAUNCH $a $(date +%T)"
    bash models/yolox/launch_gap.sh $a $s $knobs > $L 2>&1 < /dev/null &
    pid=$!
    for i in $(seq 1 180); do   # up to 30 min
      grep -q "^STARTED" $L && break
      kill -0 $pid 2>/dev/null || break
      sleep 10
    done
    if grep -q "^STARTED" $L; then pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; echo "rc=STARTED $a $(date +%T)"
    else kill -0 $pid 2>/dev/null && echo "rc=TIMEOUT $a (launcher left running)" || echo "rc=FAILED $a: $(tail -2 $L | tr '\n' ' ')"; fi
  done < models/yolox/gap/stage3.txt
done
echo FIRE4 DONE
