#!/usr/bin/env bash
# GCP twin of vast/launch.sh: spot GPU VM laid out like a vast box (/workspace, root SSH), basketball data + this repo pushed.
#   PORT=<local tunnel port> vast/gcp_launch.sh <label> <zone> [machine_type]   (default a2-highgpu-1g = 1x A100 40 GB)
# Then push with the box env (SSH_HOST=localhost, SSH_PORT=PORT).
# Writes vast/instances/<label>.env (INSTANCE_ID=gcp:<zone>:<name>) so fetch_arm.sh works unchanged.
set -euo pipefail
LABEL=${1:?label}; ZONE=${2:?zone}; MT=${3:-a2-highgpu-1g}
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(dirname "$HERE")"
DATA="${FFM_DATA:-/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3}"
KEY=$HOME/.ssh/google_compute_engine
EXTRA=(); [[ $MT == g2-* ]] || [[ $MT == a2-* ]] || EXTRA=(--accelerator "${ACC:?ACC for $MT}")
gcloud compute instances create "$LABEL" --zone "$ZONE" --machine-type "$MT" ${EXTRA[@]+"${EXTRA[@]}"} \
  ${SPOT_ARGS---provisioning-model SPOT --instance-termination-action STOP} --maintenance-policy TERMINATE \
  --image-family common-cu129-ubuntu-2204-nvidia-580 --image-project deeplearning-platform-release \
  --boot-disk-size "${DISK:-150}GB" --boot-disk-type pd-ssd --metadata install-nvidia-driver=True \
  --scopes "${SCOPES:-default}" --labels purpose=ffm --format="value(networkInterfaces[0].accessConfigs[0].natIP)" > /tmp/$LABEL.ip
IP=$(cat /tmp/$LABEL.ip); echo "created $LABEL $ZONE $IP" >&2
PORT=${PORT:?local port for the IAP tunnel}
for _ in $(seq 1 60); do
  gcloud compute ssh "$LABEL" --zone "$ZONE" --tunnel-through-iap --command "nvidia-smi -L >/dev/null 2>&1 && sudo mkdir -p /root/.ssh && sudo cp ~/.ssh/authorized_keys /root/.ssh/ && echo ok" 2>/dev/null | grep -q ok && break
  sleep 15
done
# external port 22 proved flaky; all SSH goes through a local IAP tunnel (re-open with the same command if it dies)
(nohup gcloud compute start-iap-tunnel "$LABEL" 22 --local-host-port=localhost:$PORT --zone "$ZONE" > /tmp/iap_$LABEL.log 2>&1 &)
sleep 8
printf 'INSTANCE_ID=gcp:%s:%s\nSSH_HOST=localhost\nSSH_PORT=%s\nSSH_KEY=%s\nIP=%s\n' "$ZONE" "$LABEL" "$PORT" "$KEY" "$IP" > "$HERE/instances/$LABEL.env"
ssh -i "$KEY" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR -p $PORT root@localhost "nvidia-smi --query-gpu=name --format=csv,noheader"
