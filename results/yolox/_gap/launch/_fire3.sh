#!/usr/bin/env bash
cd "/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
export YOLOX_SRC="$PWD/results/yolox/_gap/yolox_src_8d71c7f.tgz"
for s in 0 1 2; do
  while read -r g knobs; do
    echo "LAUNCH ${g}_s$s $(date +%T)"
    bash models/yolox/launch_gap.sh ${g}_s$s $s $knobs > results/yolox/_gap/launch/${g}_s$s.log 2>&1 < /dev/null
    echo "rc=$? ${g}_s$s $(tail -1 results/yolox/_gap/launch/${g}_s$s.log)"
  done < models/yolox/gap/stage3.txt
done
echo FIRE3 DONE
