#!/usr/bin/env bash
# Local: rent a box for one RTMDet arm and start it robustly: vast/launch.sh rents + uploads (its last ssh step can
# hang, so it is given at most 10 min after the env file appears), then finish_launch.sh verifies/completes the setup
# and starts the run.   PREDICT_TEST=0|1 models/rtmdet/relaunch.sh <arm> <seed> [make_cfg opts...]
set -uo pipefail
ARM=$1; SEED=$2; shift 2
HERE="$(cd "$(dirname "$0")/../.." && pwd)"
Q=${RTM_Q:-'gpu_ram>=24 num_gpus=1 compute_cap>=800 cpu_arch=amd64 cpu_cores_effective>=16 cuda_max_good>=12.1 gpu_name in [RTX_4090,A100_SXM4,A100_PCIE,L40S,RTX_6000Ada,H100_SXM,H100_PCIE]'}
L=ffm-rtmdet-$ARM; E="$HERE/vast/instances/$L.env"; LOG="$HERE/results/rtmdet/_launch/$ARM.log"
FFM_WAIT_MIN=${FFM_WAIT_MIN:-15} env -u HF_KEY "$HERE/vast/launch.sh" "$L" "$Q" pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel 80 > "$LOG" 2>&1 < /dev/null &
pid=$!
while kill -0 $pid 2>/dev/null && [ ! -f "$E" ]; do sleep 10; done
[ -f "$E" ] || { echo "$ARM: RENT FAILED: $(grep -v '^tar:' "$LOG" | tail -1)"; exit 1; }
for i in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 10; done
pkill -P $pid 2>/dev/null; kill $pid 2>/dev/null
PREDICT_TEST=${PREDICT_TEST:-1} bash "$HERE/models/rtmdet/finish_launch.sh" "$ARM" "$SEED" "$@" 2>&1 | grep -v "Welcome\|Have fun" | tail -1
