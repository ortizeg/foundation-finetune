#!/usr/bin/env bash
# Rent one vast.ai box, wait for SSH, copy the dataset + this repo onto it.
#
#   vast/launch.sh <label> "<offer query>" [image] [disk_gb]
#
#   vast/launch.sh ffm-florence2 'gpu_name=RTX_4090 num_gpus=1'
#   vast/launch.sh ffm-qwen3vl  'gpu_name=A100_SXM4 gpu_ram>=79 num_gpus=1' pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel 150
#   vast/launch.sh ffm-owlv2-t4 'gpu_name=Tesla_T4 num_gpus=1'
#
# Prints the instance id and an ssh line on the last two lines, and writes them to
# vast/instances/<label>.env (INSTANCE_ID, SSH_HOST, SSH_PORT) for later calls.
# On the box: /workspace/data/raw (10-class export), /workspace/data/merged5
# (prepared), /workspace/ffm (this repo, without models/*/upstream checkouts),
# and /root/.hf_token.
set -euo pipefail
LABEL=${1:?label}
QUERY=${2:?offer query}
IMAGE=${3:-pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel}
DISK=${4:-80}
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(dirname "$HERE")"
DATA="${FFM_DATA:-/Users/ortizeg/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3}"
KEY="${FFM_SSH_KEY:-$HOME/.ssh/id_rsa}"
mkdir -p "$HERE/instances"
# ~/.zshrc is zsh, not bash: pull just the HF token out of it instead of sourcing.
HF_KEY="${HF_KEY:-$(zsh -ic 'printf %s "$HF_KEY"' 2>/dev/null)}"

OFFER=$(vastai search offers "$QUERY rentable=true verified=true reliability>0.97 inet_down>200 disk_space>=$DISK" -o dph --raw \
  | python3 -c "import json,sys;o=json.load(sys.stdin);print(o[0]['id'] if o else '')")
[ -n "$OFFER" ] || { echo "no offer for: $QUERY" >&2; exit 2; }
ID=$(vastai create instance "$OFFER" --image "$IMAGE" --disk "$DISK" --ssh --direct --label "$LABEL" --raw \
  | python3 -c "import json,sys;print(json.load(sys.stdin)['new_contract'])")
echo "created $ID from offer $OFFER" >&2

# Wait for boot (FFM_WAIT_MIN, default 15). Try the vast SSH proxy first, then the
# direct public IP/port: the proxy sometimes refuses or drops connections.
for _ in $(seq 1 $(( ${FFM_WAIT_MIN:-15} * 6 ))); do
  # Tolerate vast API errors (e.g. HTTP 429 rate limits): an unparsable reply just
  # means "not ready yet", never a crash that would orphan an already-created box.
  read -r STATUS PHOST PPORT DHOST DPORT < <(vastai show instance "$ID" --raw 2>/dev/null | python3 -c "
import json,sys
try:
    i=json.load(sys.stdin); d=(i.get('ports') or {}).get('22/tcp') or [{}]
    print(i.get('actual_status'),i.get('ssh_host'),i.get('ssh_port'),i.get('public_ipaddr') or '-',d[0].get('HostPort') or '-')
except Exception:
    print('api_error - - - -')") || true
  if [ "$STATUS" = "running" ]; then
    HOST=""
    for HP in "$PHOST:$PPORT" "$DHOST:$DPORT"; do
      H=${HP%%:*}; P=${HP##*:}; [ "$H" = "-" ] || [ "$P" = "-" ] && continue
      if ssh -i "$KEY" -o StrictHostKeyChecking=no -o ConnectTimeout=10 -o BatchMode=yes -p "$P" "root@$H" true 2>/dev/null; then HOST=$H; PORT=$P; break; fi
    done
    [ -n "$HOST" ] && break
  fi
  sleep 10
done
[ -n "${HOST:-}" ] || STATUS="unreachable:$STATUS"
[ "$STATUS" = "running" ] || { echo "instance $ID never came up (status=$STATUS); destroying" >&2; vastai destroy instance "$ID" -y >/dev/null 2>&1 || echo y | vastai destroy instance "$ID"; exit 3; }

printf 'INSTANCE_ID=%s\nSSH_HOST=%s\nSSH_PORT=%s\nSSH_KEY=%s\n' "$ID" "$HOST" "$PORT" "$KEY" > "$HERE/instances/$LABEL.env"
SSH=(ssh -i "$KEY" -o StrictHostKeyChecking=no -o ServerAliveInterval=30 -p "$PORT" "root@$HOST")

"${SSH[@]}" "mkdir -p /workspace/data/raw /workspace/ffm && touch ~/.no_auto_tmux"
tar -C "$DATA" -czf - . | "${SSH[@]}" "tar -C /workspace/data/raw -xzf -"
tar -C "$REPO" --exclude='./models/*/upstream' --exclude='./models/*/onnx' --exclude='./.pixi' --exclude='./results' --exclude='./.git' --exclude='./vast/instances' -czf - . \
  | "${SSH[@]}" "tar -C /workspace/ffm -xzf -"
printf '%s' "$HF_KEY" | "${SSH[@]}" "cat > /root/.hf_token && chmod 600 /root/.hf_token"
"${SSH[@]}" "pip install -q pycocotools >/dev/null 2>&1; cd /workspace/ffm && python3 common/prepare_data.py --src /workspace/data/raw --out /workspace/data/merged5 >/dev/null && python3 common/make_subsets.py --merged5 /workspace/data/merged5 --out /workspace/data/subsets >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader"

echo "$ID"
echo "${SSH[*]}"
