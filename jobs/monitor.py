"""Watch the vast.ai account and send a phone alert. It only reads: it never destroys.

    python3 jobs/monitor.py status      # what it would say right now; sends nothing
    python3 jobs/monitor.py install     # run every 10 minutes under launchd (macOS)
    python3 jobs/monitor.py test        # send a test alert
    python3 jobs/monitor.py uninstall

It alerts when:
  * a machine's name starts with neither ``ffm-`` nor ``yxl-``;
  * an ``ffm-job-`` machine is not in the launcher's record (a copied name);
  * a recorded run outlives its time limit, or any other machine its first day,
    stopped or not;
  * credit falls faster than the listed machines explain;
  * it cannot read the account three times in a row.
It also says once when any other machine it has no record of appears.

Files, in FFM_HOME (default ~/.config/ffm): ``ntfy_topic``, ``launched.jsonl``
(written by launch.py), ``monitor_key`` (optional: a read-only vast.ai key;
without it the vast CLI's key is used), ``monitor_state.json``, ``monitor.log``.
Alerts go to https://ntfy.sh and hold a machine id and a reason, nothing else.

Standard library only, and Python 3.9: launchd runs it with /usr/bin/python3.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import plistlib
import secrets
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, NamedTuple

PREFIXES = ("ffm-", "yxl-")
OURS = "ffm-job-"
EVERY_SECONDS = 600
RECORD_GRACE = 5 * 60  # the launcher writes its record right after renting
TTL_GRACE = 15 * 60
MAX_AGE = 24 * 3600  # for machines with no recorded time limit
REPEAT = 3600
RATE_MEMORY = 3600  # charges can post after a machine has gone
CREDIT_SLACK = 0.50  # dollars: traffic charges and rounding
BLIND_AFTER = 3
LABEL = "com.ffm.monitor"


class Alert(NamedTuple):
    key: str
    text: str
    once: bool = False


def home() -> Path:
    return Path(os.environ.get("FFM_HOME") or Path.home() / ".config/ffm")


# --- the record of what we launched ------------------------------------------------


def record(instance: int, ttl_seconds: int) -> None:
    home().mkdir(parents=True, exist_ok=True)
    row = {"id": instance, "ttl_seconds": ttl_seconds, "launched": time.time()}
    with (home() / "launched.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")


def recorded() -> dict[int, dict[str, float]]:
    rows: dict[int, dict[str, float]] = {}
    try:
        lines = (home() / "launched.jsonl").read_text().splitlines()
    except FileNotFoundError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
            rows[int(row["id"])] = {k: float(row[k]) for k in ("ttl_seconds", "launched")}
        except (ValueError, KeyError, TypeError):
            continue
    return rows


# --- the rules ---------------------------------------------------------------------


def check(
    instances: list[dict[str, Any]],
    credit: float,
    ledger: dict[int, dict[str, float]],
    state: dict[str, Any],
    now: float,
) -> tuple[list[Alert], dict[str, Any]]:
    """What is wrong now, and what to remember for next time."""
    alerts: list[Alert] = []
    # Measured from the last pass, so a machine that left while this Mac slept still counts.
    last = float(state.get("at", now))
    seen: dict[str, list[float]] = {
        k: v for k, v in state.get("seen", {}).items() if last - v[1] <= RATE_MEMORY
    }
    for row in instances:
        i = int(row["id"])
        name = str(row.get("label") or "")
        age = now - float(row.get("start_date") or now)
        rate = float(row.get("dph_total") or 0)
        seen[str(i)] = [max(rate, seen.get(str(i), [0.0])[0]), now]
        mine = ledger.get(i)
        if not name.startswith(PREFIXES):
            alerts.append(Alert(f"name:{i}", f"{i}: name starts with neither ffm- nor yxl-"))
        elif mine is None and name.startswith(OURS):
            if age > RECORD_GRACE:
                alerts.append(Alert(f"record:{i}", f"{i}: named like our job, but we did not launch it"))
        elif mine is None:
            alerts.append(Alert(f"new:{i}", f"{i}: new machine, no record of it here", once=True))
        if mine is not None:
            if now - mine["launched"] > mine["ttl_seconds"] + TTL_GRACE:
                alerts.append(Alert(f"late:{i}", f"{i}: past its time limit and still exists"))
        elif age > MAX_AGE:
            alerts.append(Alert(f"old:{i}", f"{i}: more than {MAX_AGE // 3600} h old"))

    if "credit" in state:
        hours = max(0.0, now - state["at"]) / 3600
        explained = sum(v[0] for v in seen.values()) * hours * 1.2 + CREDIT_SLACK
        if state["credit"] - credit > explained:
            alerts.append(Alert("credit", "credit fell faster than the listed machines explain"))
    return alerts, {"seen": seen, "credit": credit, "at": now}


def due(alerts: list[Alert], sent: dict[str, float], now: float) -> list[Alert]:
    return [a for a in alerts if a.key not in sent or (not a.once and now - sent[a.key] >= REPEAT)]


# --- the outside world -------------------------------------------------------------


def api_key() -> str:
    own = home() / "monitor_key"
    path = own if own.exists() else Path.home() / ".config/vastai/vast_api_key"
    return path.read_text().strip()


def get(path: str, key: str) -> Any:
    base = os.environ.get("FFM_VAST_URL", "https://console.vast.ai")
    request = urllib.request.Request(base + path, headers={"Authorization": f"Bearer {key}"})
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)


def account() -> tuple[list[dict[str, Any]], float]:
    key = api_key()
    query = {"select_filters": "{}", "order_by": '[{"col": "id", "dir": "asc"}]', "limit": "25"}
    instances: list[dict[str, Any]] = []
    while True:
        page = get("/api/v1/instances/?" + urllib.parse.urlencode(query), key)
        instances += page["instances"]  # a reply without this is an error, not an empty account
        if not page.get("next_token"):
            break
        query["after_token"] = page["next_token"]
    return instances, float(get("/api/v0/users/current/", key)["credit"])


def topic() -> str:
    path = home() / "ntfy_topic"
    if not path.exists():
        home().mkdir(parents=True, exist_ok=True)
        path.touch(mode=0o600)
        path.write_text(f"ffm-{secrets.token_hex(12)}\n")
    return path.read_text().strip()


def notify(text: str, urgent: bool = True) -> bool:
    base = os.environ.get("FFM_NTFY_URL", "https://ntfy.sh")
    request = urllib.request.Request(
        f"{base}/{topic()}",
        data=text.encode(),
        headers={"Title": "vast monitor", "Priority": "high" if urgent else "default"},
    )
    try:
        with urllib.request.urlopen(request, timeout=30):
            return True
    except (OSError, http.client.HTTPException) as e:
        print(f"could not send an alert: {type(e).__name__}", file=sys.stderr)
        return False


# --- one pass ----------------------------------------------------------------------


def load_state() -> dict[str, Any]:
    try:
        state = json.loads((home() / "monitor_state.json").read_text())
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def save_state(state: dict[str, Any]) -> None:
    home().mkdir(parents=True, exist_ok=True)
    part = home() / "monitor_state.part"
    part.write_text(json.dumps(state))
    part.replace(home() / "monitor_state.json")


def run(now: float) -> int:
    state = load_state()
    sent: dict[str, float] = state.get("sent", {})
    stamp = time.strftime("%Y-%m-%d %H:%M", time.localtime(now))
    try:
        instances, credit = account()
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as e:
        why = f"HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else type(e).__name__
        state["failures"] = state.get("failures", 0) + 1
        blind = Alert("blind", f"monitor cannot read vast.ai ({why})")
        if state["failures"] >= BLIND_AFTER and due([blind], sent, now) and notify(blind.text):
            state["sent"] = {**sent, blind.key: now}
        save_state(state)
        print(f"{stamp} cannot read vast.ai: {why} ({state['failures']} in a row)")
        return 1

    alerts, new = check(instances, credit, recorded(), state, now)
    failed = False
    for alert in due(alerts, sent, now):
        if notify(alert.text, urgent=not alert.once):
            sent[alert.key] = now
            print(f"{stamp} alerted: {alert.text}")
        else:
            failed = True
    if failed and "credit" in state:
        # Keep the old baseline so an undelivered credit alert is raised again.
        new.update(credit=state["credit"], at=state["at"])
    # Forget machines that are gone; keep the rest so alerts are not repeated early.
    here = {str(int(r["id"])) for r in instances}
    new["sent"] = {k: v for k, v in sent.items() if ":" not in k or k.split(":")[1] in here}
    new["sent"].pop("blind", None)
    save_state(new)
    print(f"{stamp} {len(instances)} machine(s), {len(alerts)} finding(s)")
    return 1 if failed else 0


def status() -> int:
    instances, credit = account()
    alerts, _ = check(instances, credit, recorded(), load_state(), time.time())
    print(f"credit ${credit:.2f}, {len(instances)} machine(s)")
    for r in instances:
        print(f"  {r['id']}  {r.get('label')}  {r.get('actual_status')}  ${r.get('dph_total') or 0:.2f}/h")
    for a in alerts:
        print(f"finding: {a.text}")
    return 0


# --- launchd -----------------------------------------------------------------------


def plist_path() -> Path:
    return Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"


def launchctl(*args: str) -> int:
    return subprocess.run(["launchctl", *args], capture_output=True, check=False).returncode


def install() -> int:
    home().mkdir(parents=True, exist_ok=True)
    # A copy outside the repo: a deleted worktree or a branch switch cannot stop it.
    script = home() / "monitor.py"
    shutil.copyfile(__file__, script)
    log = str(home() / "monitor.log")
    agent: dict[str, Any] = {
        "Label": LABEL,
        "ProgramArguments": ["/usr/bin/python3", str(script), "run"],
        "StartInterval": EVERY_SECONDS,
        "RunAtLoad": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }
    if os.environ.get("FFM_HOME"):
        agent["EnvironmentVariables"] = {"FFM_HOME": str(home())}
    topic()
    plist_path().parent.mkdir(parents=True, exist_ok=True)
    plist_path().write_bytes(plistlib.dumps(agent))
    domain = f"gui/{os.getuid()}"
    launchctl("bootout", f"{domain}/{LABEL}")
    if launchctl("bootstrap", domain, str(plist_path())):
        print(f"launchctl could not load {plist_path()}", file=sys.stderr)
        return 1
    print(
        f"installed: runs every {EVERY_SECONDS // 60} min, log {log}\n"
        f"on your phone, install the ntfy app and subscribe to the topic in:\n"
        f"  cat {home() / 'ntfy_topic'}"
    )
    return 0


def uninstall() -> int:
    launchctl("bootout", f"gui/{os.getuid()}/{LABEL}")
    plist_path().unlink(missing_ok=True)
    print("monitor removed")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("verb", choices=("run", "status", "test", "install", "uninstall"))
    verb = ap.parse_args(argv).verb
    if verb == "run":
        return run(time.time())
    if verb == "status":
        return status()
    if verb == "test":
        return 0 if notify("test alert: the monitor can reach you", urgent=False) else 1
    return install() if verb == "install" else uninstall()


if __name__ == "__main__":
    sys.exit(main())
