#!/usr/bin/env bash
# Run several YOLOX arms back to back on one box. Each line of /workspace/chain.txt:
#   <arm> <seed> <EXP path relative to /workspace/YOLOX> <exp opts...>
# Optional: WAIT_FOR=<arm> waits until that arm's FINISHED/FAILED line appears in finish.log first.
if [ -n "${WAIT_RE:-}" ]; then until grep -qE "$WAIT_RE" /workspace/finish.log 2>/dev/null; do sleep 30; done; fi
while read -r ARM SEED EXPF OPTS; do
  [ -z "$ARM" ] && continue
  rm -rf /workspace/YOLOX/YOLOX_outputs/$ARM
  cd /workspace && EXP=$EXPF B=16 PREDICT_TEST=1 EXPORT=0 PUSH=0 bash /workspace/ffm/models/yolox/run_arm.sh $ARM $SEED 640 $OPTS > /workspace/run_$ARM.log 2>&1 < /dev/null
done < /workspace/chain.txt
echo "CHAIN DONE" >> /workspace/finish.log
