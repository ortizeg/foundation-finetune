#!/usr/bin/env bash
# Local: rent one vast offer for the Objects365 run, push the YOLOX tree, start the on-box boot (deps + BAAI download).
#   vast_o365.sh <label> <offer_id> <disk_gb>
set -euo pipefail
L=$1; OFFER=$2; DISK=$3
FF="/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/code/foundation-finetune"
S=/private/tmp/claude-501/-Users-ortizeg-1Projects-------Next-Play-code-object-detection-eval/777b4ba8-776f-4088-9c18-1a79ecaef6ed/scratchpad
KEY=$HOME/.ssh/id_rsa
ID=$(vastai create instance "$OFFER" --image pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel --disk $DISK --ssh --direct --label "$L" --raw < /dev/null | python3 -c "import json,sys;print(json.load(sys.stdin)['new_contract'])")
echo "created $ID"
for _ in $(seq 1 90); do
  read -r ST H P < <(vastai show instance "$ID" --raw < /dev/null 2>/dev/null | python3 -c "import json,sys
try:
  i=json.load(sys.stdin);print(i.get('actual_status'),i.get('ssh_host'),i.get('ssh_port'))
except Exception: print('x - -')") || true
  if [ "$ST" = running ] && ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes -p "$P" root@$H true < /dev/null 2>/dev/null; then break; fi
  sleep 10
done
[ "$ST" = running ] || { echo "never came up ($ST); destroying"; vastai destroy instance "$ID" -y < /dev/null; exit 3; }
printf 'INSTANCE_ID=%s\nSSH_HOST=%s\nSSH_PORT=%s\nSSH_KEY=%s\n' "$ID" "$H" "$P" "$KEY" > "$FF/vast/instances/$L.env"
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -o LogLevel=ERROR -p "$P" root@$H)
"${SSH[@]}" "touch ~/.no_auto_tmux; mkdir -p /workspace/YOLOX; cat > /workspace/yolox_src.tgz && tar -C /workspace/YOLOX -xzf /workspace/yolox_src.tgz" < $S/yolox_src.tgz
"${SSH[@]}" 'cat > /workspace/boot.sh <<B
set -x
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq pigz aria2) > /workspace/apt.log 2>&1
pip install -q loguru tabulate thop tqdm psutil tensorboard pycocotools opencv-python-headless ninja "torch==2.5.1" "torchvision==0.20.1" > /workspace/pip.log 2>&1
python3 -c "import torch;print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))" >> /workspace/finish.log
nproc >> /workspace/finish.log; df -h /workspace | tail -1 >> /workspace/finish.log
SRC=baai PAR=12 bash /workspace/YOLOX/tools/perf/o365_prep.sh > /workspace/o365_prep.log 2>&1 || echo "PREP FAILED" >> /workspace/finish.log
B
cd /workspace && (setsid nohup bash /workspace/boot.sh > /workspace/boot.log 2>&1 < /dev/null &) && echo BOOT STARTED'
