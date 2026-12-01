#!/usr/bin/env bash
# Every step of the first run, one subcommand each, in this order:
#
#   mini    jobs/first_run.sh tools                    install gcloud, sign in, store the vast.ai key
#   mini    jobs/first_run.sh key                      only replace the vast.ai key
#   mini    jobs/first_run.sh gcs PROJECT BUCKET       create the bucket and signing account
#   laptop  jobs/first_run.sh data BUCKET [DATASET]    upload the data, test labels removed
#   mini    jobs/first_run.sh check                    dry runs: rents nothing
#   mini    jobs/first_run.sh smoke                    SPENDS (ceiling about $0.60)
#   mini    jobs/first_run.sh full                     SPENDS (ceiling about $2.20)
#   any     jobs/first_run.sh status                   last run's heartbeat and live instances
#
# SEED (default 3) picks the seed. Settings are kept in ~/.ffm-jobs.env.
set -euo pipefail
# Our output is piped through tee: without this Python holds it back until it exits.
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")/.."
CONFIG=${FFM_CONFIG:-$HOME/.ffm-jobs.env}
LAST=$CONFIG.last-run
SEED=${SEED:-3}
DATASET="$HOME/1Projects/⛹️‍♂️ Next Play/data/basketball-player-detection-3"

die() { echo "error: $*" >&2; exit 1; }
need() { command -v "$1" >/dev/null || die "$1 not found: $2"; }
vast() {
  if command -v vastai >/dev/null; then vastai "$@"; else uvx --from vastai vastai "$@"; fi
}
py() {
  if [ -n "${FFM_PYTHON:-}" ]; then
    "$FFM_PYTHON" "$@"
  elif command -v uv >/dev/null; then
    uv run --no-project --python 3.12 python "$@"
  else
    python3 "$@"
  fi
}
load() {
  [ -f "$CONFIG" ] || die "no $CONFIG: run 'jobs/first_run.sh gcs PROJECT BUCKET' first"
  # shellcheck disable=SC1090
  . "$CONFIG"
  export FFM_GCS FFM_SIGNER FFM_GCS_REGION
}
# ids and labels of our instances that still exist
ours() {
  vast show instances --raw | py -c 'import json, sys
for i in json.load(sys.stdin):
    if str(i.get("label")).startswith("ffm-job-"):
        print(i["id"], i["label"], i.get("actual_status"))'
}

tools() {
  need brew "install Homebrew first"
  need uv "brew install uv"
  command -v gcloud >/dev/null || brew install --cask gcloud-cli
  [ -n "$(gcloud config get-value account 2>/dev/null)" ] || gcloud auth login
  key
}

key() {
  local value reply
  printf 'vast.ai API key (https://cloud.vast.ai/manage-keys/, input hidden): '
  read -rs value && echo
  [ -n "$value" ] || die "no key entered"
  vast set api-key "$value" >/dev/null
  reply=$(vast show user --raw 2>&1) || true
  printf '%s' "$reply" | py -c 'import json, sys
try:
    print("vast.ai accepted the key; credit: $%.2f" % json.load(sys.stdin)["credit"])
except (ValueError, KeyError, TypeError):
    sys.exit(1)' || die "vast.ai rejected the key: ${reply:0:200}
Create a new API key on that page, copy it when it is shown, and run: jobs/first_run.sh key"
  echo "Now check on https://cloud.vast.ai/billing/ that auto top-up (auto-billing) is OFF."
}

gcs() {
  local project=${1:?usage: gcs PROJECT BUCKET} bucket=${2:?usage: gcs PROJECT BUCKET} email
  need gcloud "run 'jobs/first_run.sh tools' first"
  email=$(gcloud config get-value account 2>/dev/null)
  [ -n "$email" ] || die "gcloud is not signed in"
  PROJECT=$project BUCKET=$bucket USER_EMAIL=$email jobs/setup_gcs.sh --apply
  printf 'FFM_GCS=gs://%s\nFFM_SIGNER=ffm-signer@%s.iam.gserviceaccount.com\nFFM_GCS_REGION=%s\n' \
    "$bucket" "$project" "${REGION:-us-central1}" >"$CONFIG"
  echo "saved $CONFIG"
}

data() {
  local bucket=${1:?usage: data BUCKET [DATASET]} src=${2:-$DATASET} out
  need gcloud "install it and run 'gcloud auth login'"
  [ -f "$src/test/_annotations.coco.json" ] || die "no dataset at: $src"
  out=$(mktemp -d)
  py jobs/stage_data.py --src "$src" --out "$out" --upload "gs://${bucket#gs://}"
  rm -rf "$out"
}

check() {
  load
  need gcloud "run 'jobs/first_run.sh tools' first"
  echo "== data bundle (test annotations must be 0)"
  gcloud storage cat "$FFM_GCS/data/basketball-player-detection-3/manifest.json"
  echo
  echo "== signing (a URL is made and thrown away)"
  sleep "${FFM_POLL_SECONDS:-0}"
  gcloud storage sign-url "$FFM_GCS/data/basketball-player-detection-3/manifest.json" \
    --duration=60s --region="$FFM_GCS_REGION" --impersonate-service-account="$FFM_SIGNER" \
    --format=json >/dev/null || die "signing failed (new permissions can take a few minutes: retry)"
  echo ok
  echo "== vast.ai"
  local running
  running=$(ours) || die "cannot list vast.ai instances (is the API key set?)"
  echo "${running:-no ffm-job instances running}"
  echo "== dry runs"
  py jobs/launch.py --seed "$SEED" --smoke
  py jobs/launch.py --seed "$SEED"
}

# launch NAME [--smoke]: confirm, rent, wait for the result, check the box is gone
launch() {
  local name=$1 log run_url result="" left="" tries
  shift
  load
  py jobs/launch.py --seed "$SEED" "$@"
  printf '\nThis RENTS a machine and spends money. Type %s to go: ' "$name"
  read -r answer
  [ "$answer" = "$name" ] || die "not confirmed; nothing rented"
  log=$(mktemp)
  # caffeinate: this machine must stay awake until the first heartbeat.
  if command -v caffeinate >/dev/null; then
    caffeinate -i jobs/first_run.sh _go "$@" | tee "$log"
  else
    jobs/first_run.sh _go "$@" | tee "$log"
  fi
  run_url=$(sed -n 's/^result  gcloud storage ls \(.*\)\/$/\1/p' "$log")
  [ -n "$run_url" ] || die "launch did not report a run folder; check: jobs/first_run.sh status"
  echo "$run_url" >"$LAST"
  echo
  echo "Waiting for the result. Ctrl-C is safe now: the box carries on by itself."
  while [ -z "$result" ]; do
    for marker in DONE FAILED; do
      if result=$(gcloud storage cat "$run_url/$marker" 2>/dev/null); then break; fi
    done
    [ -n "$result" ] && break
    # No marker and no box means nothing more is coming. A failed listing proves nothing.
    if left=$(ours) && [ -z "$left" ]; then
      sleep "${FFM_POLL_SECONDS:-60}"
      result=$(gcloud storage cat "$run_url/DONE" 2>/dev/null ||
        gcloud storage cat "$run_url/FAILED" 2>/dev/null) ||
        die "the box is gone and left no DONE or FAILED in $run_url"
      break
    fi
    printf '%s  ' "$(date +%H:%M)"
    gcloud storage cat "$run_url/heartbeat.json" 2>/dev/null || true
    echo
    sleep "${FFM_POLL_SECONDS:-60}"
  done
  echo "$result"
  for tries in 1 2 3 4 5 6 7 8 9 10; do
    if left=$(ours); then
      [ -z "$left" ] && break
    else
      left="(cannot list vast.ai instances: check https://cloud.vast.ai/instances/)"
    fi
    echo "box not confirmed gone (check $tries of 10)"
    sleep "${FFM_POLL_SECONDS:-30}"
  done
  if [ -n "$left" ]; then
    echo "$left"
    die "STILL BILLING: run  uvx --from vastai vastai destroy instance <id> -y"
  fi
  echo "no ffm-job instance left"
  case $result in
    *'"status": "DONE"'*) echo "$name run: DONE ($run_url)" ;;
    *) die "$name run FAILED; logs: $run_url/run.tar.gz" ;;
  esac
}

status() {
  load
  if [ -f "$LAST" ]; then
    gcloud storage ls "$(cat "$LAST")/"
    gcloud storage cat "$(cat "$LAST")/heartbeat.json" && echo
  fi
  echo "== instances"
  ours
}

case ${1:-} in
  tools) tools ;;
  key) key ;;
  gcs) shift && gcs "$@" ;;
  data) shift && data "$@" ;;
  check) check ;;
  smoke) launch smoke --smoke ;;
  full) launch full ;;
  status) status ;;
  _go) shift && load && py jobs/launch.py --seed "$SEED" "$@" --go ;;
  *) sed -n '2,13p' jobs/first_run.sh && exit 2 ;;
esac
