#!/usr/bin/env bash
# Watcher for the seed-1 peft run (bracketed pattern so pkill cannot match this watcher).
cd /workspace/ffm/models/llmdet
setsid nohup bash auto_finish.sh peft peft_s1 "[t]rain.py --arm peft.*seed 1" > /workspace/finish_peft_s1.log 2>&1 < /dev/null &
