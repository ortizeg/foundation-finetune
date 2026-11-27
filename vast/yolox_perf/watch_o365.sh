#!/usr/bin/env bash
# Emit: each new epoch, each val AP, errors, process death, run exit. Exits on train exit or death.
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"; source "$FF/vast/instances/ffm-o365-h200.env"
last_ep=""; last_ap=""; fails=0
while true; do
  r=$(ssh -i $SSH_KEY -o StrictHostKeyChecking=no -o LogLevel=ERROR -o ConnectTimeout=30 -p $SSH_PORT root@$SSH_HOST '
    f=$(ls -t /workspace/o365_train_*.log | head -1)
    ep=$(grep "iter: " $f | tail -1 | grep -oE "epoch: [0-9]+/[0-9]+" )
    eta=$(grep "iter: " $f | tail -1 | grep -oE "ETA: [0-9:]+|iter_time: [0-9.]+s" | tr "\n" " ")
    ap=$(grep -E "Average Precision  \(AP\) @\[ IoU=0.50:0.95 \| area=   all" $f | tail -1 | grep -oE "= [0-9.]+$")
    nap=$(grep -c -E "Average Precision  \(AP\) @\[ IoU=0.50:0.95 \| area=   all" $f)
    err=$(grep -m1 -E "Traceback|out of memory|NCCL error|RuntimeError" $f | cut -c1-160)
    alive=$(pgrep -f "[y]olox.tools.train" | wc -l)
    ex=$(awk "/train start/{e=0} /train exit/{e=\$0} END{if(e) print e}" /workspace/finish.log)
    echo "$ep|$eta|$nap $ap|$err|$alive|$ex"' < /dev/null 2>/dev/null) || { fails=$((fails+1)); [ $fails -ge 5 ] && echo "H200 box unreachable for ~25 min"; sleep 300; continue; }
  fails=0
  IFS="|" read ep eta ap err alive ex <<< "$r"
  [ -n "$err" ] && { echo "ERROR: $err"; }
  [ "$ep" != "$last_ep" ] && { echo "$ep $eta"; last_ep=$ep; }
  [ "$ap" != "$last_ap" ] && [ -n "${ap#* }" ] && { echo "val AP50:95 (eval #${ap%% *}):${ap#* }"; last_ap=$ap; }
  [ -n "$ex" ] && { echo "RUN EXIT: $ex"; exit 0; }
  [ "${alive:-0}" -eq 0 ] && { echo "training process not running (no exit line)"; exit 1; }
  sleep 300
done
