#!/usr/bin/env bash
# Local: finish a launch whose vast/launch.sh hung after the upload (data/merged5 missing, nothing running):
# push the current models/rtmdet scripts, prepare merged5, start run_arm.sh.
#   PREDICT_TEST=0|1 models/rtmdet/finish_launch.sh <arm> <seed> [make_cfg opts...]
set -euo pipefail
ARM=$1; SEED=$2; shift 2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/ffm-rtmdet-$ARM.env"
SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=15 -p "$SSH_PORT" "root@$SSH_HOST")
COPYFILE_DISABLE=1 tar -C "$HERE" --no-xattrs -czf - models/rtmdet common 2>/dev/null | "${SSH[@]}" "tar -C /workspace/ffm -xzf -"
printf '#!/usr/bin/env bash\ncd /workspace/ffm && pip install -q pycocotools >/dev/null 2>&1\n[ -d /workspace/data/merged5/train ] || python3 common/prepare_data.py --src /workspace/data/raw --out /workspace/data/merged5 >/dev/null\ncd /workspace && rm -f finish.log\nPREDICT_TEST=%s PUSH=1 exec bash /workspace/ffm/models/rtmdet/run_arm.sh %s %s %s\n' \
  "${PREDICT_TEST:-0}" "$ARM" "$SEED" "$*" | "${SSH[@]}" 'cat > /workspace/finish_launch.sh && setsid nohup bash /workspace/finish_launch.sh > /workspace/run.log 2>&1 < /dev/null & sleep 2; echo STARTED' 2>&1 | grep -v "Welcome\|Have fun"
