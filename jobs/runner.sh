#!/usr/bin/env bash
# One self-sufficient training run on a rented box. Started by bootstrap.sh, which
# has already armed the hard stop and unpacked the pinned commit into
# $FFM_WORKDIR/code. Whatever happens here, this script ends by uploading the run
# folder with a DONE or FAILED marker and destroying the box.
#
#   data (test labels withheld) -> deps -> train -> predict valid + test -> upload -> destroy
set -uo pipefail
: "${FFM_WORKDIR:?}" "${FFM_PY:?}"
CODE="$FFM_WORKDIR/code"
RUN="$FFM_WORKDIR/run"
DATA="$FFM_WORKDIR/data"
OUT="$FFM_WORKDIR/train_out"
mkdir -p "$RUN" "$DATA/raw" "$OUT"

box() { "$FFM_PY" "$CODE/jobs/box.py" "$@"; }

finish() {
  rc=$?
  trap - EXIT INT TERM HUP
  cp "$FFM_WORKDIR/bootstrap.log" "$RUN/bootstrap.log" 2>/dev/null
  box finish --exit-code "$rc"
  echo "runner done (exit $rc); destroying the box"
  "$FFM_PY" "$FFM_WORKDIR/destroy.py" now
}
trap finish EXIT
trap 'exit 130' INT TERM HUP

set -e
SLUG=$(box field slug)
ARM=$(box field arm)
SEED=$(box field seed)
MODEL="$CODE/models/$SLUG"

# 1. data: one bundle without test labels, checked before anything trains on it
box beat start # the launcher waits for this first sign of life
box get data "$FFM_WORKDIR/data.tar.gz" --sha256-key data_sha256
box step unpack -- tar -C "$DATA/raw" -xzf "$FFM_WORKDIR/data.tar.gz"
box check-data "$DATA/raw"
box step prepare -- "$FFM_PY" "$CODE/common/prepare_data.py" --src "$DATA/raw" --out "$DATA/merged5"

# 2. pinned Python packages on top of the image
DEPS=()
while IFS= read -r dep; do [ -z "$dep" ] || DEPS+=("$dep"); done < <(box field deps)
if [ "${#DEPS[@]}" -gt 0 ]; then
  box step deps -- "$FFM_PY" -m pip install -q "${DEPS[@]}"
  box step freeze -- "$FFM_PY" -m pip freeze
fi

# 3. train; every val metric is sanity-checked while it runs
TRAIN_ARGS=()
while IFS= read -r arg; do [ -z "$arg" ] || TRAIN_ARGS+=("$arg"); done < <(box field train_args)
cd "$MODEL"
box step train --sanity "$OUT/train_log.jsonl" -- \
  "$FFM_PY" train.py --arm "$ARM" --seed "$SEED" --data "$DATA/merged5" --out "$OUT" "${TRAIN_ARGS[@]}"

# 4. predict once from the val-selected checkpoint
for SPLIT in valid test; do
  box step "predict_$SPLIT" -- \
    "$FFM_PY" predict.py --ckpt "$OUT/best" --split "$SPLIT" --data "$DATA/merged5" --out "$RUN/$SPLIT.json"
done
