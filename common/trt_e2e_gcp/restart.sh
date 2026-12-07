#!/usr/bin/env bash
# Re-push box_run.sh to every VM and start it again.
FF="$(cd "$(dirname "$0")/../.." && pwd)"; HERE="$FF/common/trt_e2e_gcp"
for i in ${IDS:-0 1 2 3 4 5}; do
 (
  source "$FF/vast/instances/ffm-e2egcp-$i.env"
  SSH=(ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $SSH_PORT root@localhost)
  "${SSH[@]}" "pkill -f box_run.sh; pkill -f det_e2e.py; sleep 2; true"
  "${SSH[@]}" "cat > /workspace/ffm/common/det_e2e.py" < "$FF/common/det_e2e.py"
  "${SSH[@]}" "cat > /workspace/box_run.sh" < "$HERE/box_run.sh"
  "${SSH[@]}" "(setsid nohup bash /workspace/box_run.sh $i > /workspace/box.log 2>&1 < /dev/null &); echo RESTARTED $i"
 ) &
done; wait
