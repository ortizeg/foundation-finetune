#!/usr/bin/env bash
# Launch RTMDet arms in parallel from a spec file (lines: <arm> <seed> <make_cfg opts...>); each watcher kills its
# launcher once STARTED (the final ssh can hang). No retries (no duplicate boxes).
#   bash results/rtmdet/_launch/fire.sh <spec>
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
export FFM_WAIT_MIN=${FFM_WAIT_MIN:-45}
one() {
  a=$1; s=$2; shift 2; L=results/rtmdet/_launch/$a.log
  echo "LAUNCH $a $(date +%T)"
  bash models/rtmdet/launch_arm.sh $a $s "$@" > $L 2>&1 < /dev/null &
  pid=$!
  for i in $(seq 1 480); do grep -q "^STARTED" $L && break; kill -0 $pid 2>/dev/null || break; sleep 10; done
  if grep -q "^STARTED" $L; then pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null; echo "rc=STARTED $a $(date +%T)"
  else kill -0 $pid 2>/dev/null && echo "rc=TIMEOUT $a" || echo "rc=FAILED $a: $(tail -2 $L | tr '\n' ' ')"; fi
}
while read -r a s rest; do
  [ -z "$a" ] || [ "${a:0:1}" = "#" ] && continue
  one $a $s $rest & sleep 20
done < "$1"
wait
echo FIRE DONE
