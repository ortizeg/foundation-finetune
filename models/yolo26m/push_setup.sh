#!/usr/bin/env bash
# Local: copy models/yolo26m/*.{sh,py} onto a rented box (repo files only).
set -euo pipefail
LABEL=$1
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
source "$HERE/vast/instances/$LABEL.env"
tar -C "$HERE/models" -czf - yolo26m | ssh -i "$SSH_KEY" -o StrictHostKeyChecking=no -p "$SSH_PORT" "root@$SSH_HOST" "tar -C /workspace/ffm/models -xzf -"
