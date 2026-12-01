"""Remove this box, and keep trying until it is gone. Stdlib only.

    destroy.py now                    destroy immediately
    destroy.py arm --after SECONDS    detach a guard that destroys after SECONDS

It travels inside the onstart script, so it works even when nothing else could be
downloaded. Environment:

    FFM_PROVIDER   vast | local (tests: writes <FFM_WORKDIR>/DESTROYED)
    FFM_WORKDIR    the job's working directory
    CONTAINER_ID, CONTAINER_API_KEY   set by vast.ai inside every instance
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

VAST_API = "https://console.vast.ai/api/v0"
STOP_AFTER = 10  # failed destroys before also asking for a stop (ends GPU billing)


def say(msg: str) -> None:
    print(f"[destroy {time.strftime('%FT%TZ', time.gmtime())}] {msg}", flush=True)


def workdir() -> Path:
    return Path(os.environ.get("FFM_WORKDIR", "/workspace/job"))


def vast_env() -> tuple[str, str]:
    """Instance id and per-instance key. Falls back to PID 1's environment."""
    env = dict(os.environ)
    try:
        for item in Path("/proc/1/environ").read_bytes().split(b"\0"):
            key, _, val = item.decode(errors="replace").partition("=")
            if key in ("CONTAINER_ID", "CONTAINER_API_KEY"):
                env.setdefault(key, val)
    except OSError:
        pass
    return env.get("CONTAINER_ID", ""), env.get("CONTAINER_API_KEY", "")


def vast_call(method: str, body: dict[str, str] | None = None) -> bool:
    """One API call on this instance. True when it succeeded or the box is already gone."""
    cid, key = vast_env()
    if not cid or not key:
        say("CONTAINER_ID / CONTAINER_API_KEY missing")
        return False
    api = os.environ.get("FFM_VAST_API", VAST_API)
    req = urllib.request.Request(
        f"{api}/instances/{cid}/",
        method=method,
        data=json.dumps(body or {}).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            reply = json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        say(f"{method} instance {cid}: HTTP {e.code}")
        return e.code == 404
    except (OSError, ValueError) as e:
        say(f"{method} instance {cid}: {e}")
        return False
    say(f"{method} instance {cid}: {reply}")
    return bool(reply.get("success"))


def destroy_once() -> bool:
    provider = os.environ.get("FFM_PROVIDER", "vast")
    if provider == "local":
        workdir().mkdir(parents=True, exist_ok=True)
        (workdir() / "DESTROYED").write_text(str(time.time()))
        return True
    if provider != "vast":
        say(f"unknown provider {provider!r}")
        return False
    return vast_call("DELETE")


def destroy() -> None:
    """Destroy, retrying for as long as the box lives."""
    pause = float(os.environ.get("FFM_RETRY_SECONDS", "30"))
    tries = 0
    while not destroy_once():
        tries += 1
        if tries >= STOP_AFTER and os.environ.get("FFM_PROVIDER", "vast") == "vast":
            vast_call("PUT", {"state": "stopped"})
        time.sleep(pause)


def guard(after: float) -> None:
    """The hard stop: wait, record why, destroy. Independent of the runner."""
    end = time.time() + after
    marker = workdir() / "DESTROYED"  # only the local provider writes it
    while time.time() < end:
        if marker.exists():
            return
        time.sleep(min(5.0, max(0.0, end - time.time())))
    say(f"hard stop: TTL of {after:.0f}s reached")
    box = workdir() / "code" / "jobs" / "box.py"
    if box.exists():
        try:
            subprocess.run([sys.executable, str(box), "finish", "--hard-stop"], timeout=180, check=False)
        except subprocess.TimeoutExpired:
            say("could not upload the FAILED marker in time")
    destroy()


def arm(after: float) -> None:
    workdir().mkdir(parents=True, exist_ok=True)
    with (workdir() / "guard.log").open("ab") as log:
        proc = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), "guard", "--after", str(after)],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    (workdir() / "guard.pid").write_text(str(proc.pid))
    say(f"hard stop armed: {after:.0f}s, pid {proc.pid}")


def main(argv: list[str]) -> None:
    if argv == ["now"]:
        destroy()
    elif len(argv) == 3 and argv[0] in ("arm", "guard") and argv[1] == "--after":
        {"arm": arm, "guard": guard}[argv[0]](float(argv[2]))
    else:
        sys.exit("usage: destroy.py now | arm --after SECONDS")


if __name__ == "__main__":
    main(sys.argv[1:])
