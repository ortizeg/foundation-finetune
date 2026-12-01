#!/usr/bin/env bash
# The first thing a box runs. launch.py prepends the settings and destroy.py, and
# passes the lot as the vast.ai onstart script. Order matters: the hard stop is
# armed before anything that can fail or hang.
#
# Needs: FFM_PROVIDER, FFM_TTL_SECONDS, $FFM_WORKDIR/destroy.py, and FFM_SPEC_URL (the
# instance's environment).
set -uo pipefail
export FFM_WORKDIR="${FFM_WORKDIR:-/workspace/job}" FFM_PROVIDER FFM_TTL_SECONDS
if [ -z "${FFM_PY:-}" ]; then
  FFM_PY=/opt/conda/bin/python
  [ -x "$FFM_PY" ] || FFM_PY=$(command -v python3 || command -v python)
fi
export FFM_PY
# vast.ai shells may not inherit the container environment: ask PID 1.
if [ -z "${FFM_SPEC_URL:-}" ] && [ -r /proc/1/environ ]; then
  FFM_SPEC_URL=$(tr '\0' '\n' </proc/1/environ | sed -n 's/^FFM_SPEC_URL=//p')
fi
export FFM_SPEC_URL="${FFM_SPEC_URL:-}"
mkdir -p "$FFM_WORKDIR"
exec >>"$FFM_WORKDIR/bootstrap.log" 2>&1
destroy() { "$FFM_PY" "$FFM_WORKDIR/destroy.py" now; }

# A second boot means the first run died with the box (and its timer): do not retrain.
if [ -e "$FFM_WORKDIR/started" ]; then
  echo "restarted box: destroying"
  destroy
  exit 1
fi
date +%s >"$FFM_WORKDIR/started"
"$FFM_PY" "$FFM_WORKDIR/destroy.py" arm --after "$FFM_TTL_SECONDS" || { destroy; exit 1; }

fetch() {
  "$FFM_PY" - <<'PY'
import hashlib, io, json, os, pathlib, tarfile, time, urllib.request
work = pathlib.Path(os.environ["FFM_WORKDIR"])
def get(url):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read()
        except OSError as e:
            print("download failed:", type(e).__name__, flush=True)
            time.sleep(float(os.environ.get("FFM_RETRY_SECONDS", "30")))
    raise SystemExit("giving up")
spec = get(os.environ["FFM_SPEC_URL"])
(work / "job.json").write_bytes(spec)
job = json.loads(spec)
code = get(job["urls"]["code"])
if hashlib.sha256(code).hexdigest() != job["code_sha256"]:
    raise SystemExit("code checksum mismatch")
tarfile.open(fileobj=io.BytesIO(code), mode="r:gz").extractall(work / "code")
print("code at", job["commit"])
PY
}

if fetch; then
  mkdir -p "$FFM_WORKDIR/run"
  bash "$FFM_WORKDIR/code/jobs/runner.sh" 2>&1 | tee -a "$FFM_WORKDIR/run/runner.log"
fi
# runner.sh destroys the box itself; this is reached only if it could not start.
destroy
