#!/usr/bin/env bash
# Remaining 6 arms in parallel; each watcher kills its launcher once STARTED (the final ssh hangs). No retries.
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
export YOLOX_SRC="$PWD/results/yolox/_gap/yolox_src_8d71c7f.tgz"
one() {
  a=$1; s=$2; shift 2; L=results/yolox/_gap/launch/$a.log
  echo "LAUNCH $a $(date +%T)"
  bash models/yolox/launch_gap.sh $a $s "$@" > $L 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 360); do grep -q "^STARTED" $L && break; kill -0 $pid 2>/dev/null || break; sleep 10; done
  if grep -q "^STARTED" $L; then pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; echo "rc=STARTED $a $(date +%T)"
  else kill -0 $pid 2>/dev/null && echo "rc=TIMEOUT $a" || echo "rc=FAILED $a: $(tail -2 $L | tr '\n' ' ')"; fi
}
for s in 0 1 2; do
  one gap_tal_s$s $s assigner tal & sleep 20
done
wait
echo FIRE6 DONE
