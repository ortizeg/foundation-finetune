"""Everything runner.sh needs that is awkward in shell. Runs on the box, stdlib only.

    box.py get URL_KEY DEST [--sha256-key KEY]   download a job-spec URL
    box.py field KEY                             print a job-spec value
    box.py check-data RAW_DIR                    refuse a bundle that holds test labels
    box.py step NAME [--sanity LOG] -- CMD...    run a step: log, heartbeat, deadline, sanity
    box.py beat STAGE                            write and upload one heartbeat
    box.py finish [--exit-code N | --hard-stop]  write meta.json, upload, DONE or FAILED

The job spec is $FFM_WORKDIR/job.json. The box holds no storage credentials: every
transfer uses a signed URL from the spec, good for exactly one object.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

EXIT_DEADLINE = 124
EXIT_SANITY = 3
CONTENT_TYPE = "application/octet-stream"  # the launcher signs uploads with this header
MAX_NONFINITE = 20  # train.py skips such steps; this many means the run is broken


def workdir() -> Path:
    return Path(os.environ.get("FFM_WORKDIR", "/workspace/job"))


def run_dir() -> Path:
    d = workdir() / "run"
    d.mkdir(parents=True, exist_ok=True)
    return d


def spec() -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((workdir() / "job.json").read_text())
    return loaded


def started_at() -> float:
    return float((workdir() / "started").read_text())


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def say(msg: str) -> None:
    print(f"[box {time.strftime('%FT%TZ', time.gmtime())}] {msg}", flush=True)


def reason(text: str) -> None:
    """Keep the first failure reason: later ones are usually consequences."""
    path = run_dir() / "reason.txt"
    if not path.exists():
        path.write_text(text)
    say(f"reason: {text}")


# --- transfers -----------------------------------------------------------------


def _local(url: str) -> Path | None:
    parts = urllib.parse.urlsplit(url)
    return Path(urllib.request.url2pathname(parts.path)) if parts.scheme == "file" else None


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = _local(url)
    if src:
        shutil.copyfile(src, dest)
        return
    with urllib.request.urlopen(url, timeout=120) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out, 1 << 20)


def upload(src: Path, url: str) -> None:
    dest = _local(url)
    if dest:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)
        return
    with src.open("rb") as f:
        req = urllib.request.Request(
            url,
            data=f,
            method="PUT",
            headers={"Content-Type": CONTENT_TYPE, "Content-Length": str(src.stat().st_size)},
        )
        with urllib.request.urlopen(req, timeout=600):
            pass


def retry(what: str, fn: Any, until: float, pause: float | None = None) -> bool:
    """Run ``fn`` until it works or ``until`` passes. Always tries at least once."""
    pause = float(os.environ.get("FFM_RETRY_SECONDS", "30")) if pause is None else pause
    while True:
        try:
            fn()
            return True
        except (OSError, http.client.HTTPException) as e:
            # Never print the exception's URL: it is a credential.
            code = f" HTTP {e.code}" if isinstance(e, urllib.error.HTTPError) else ""
            say(f"{what} failed:{code} {type(e).__name__}")
            if time.time() + pause >= until:
                return False
            time.sleep(pause)


# --- data ------------------------------------------------------------------------


def check_data(raw: Path) -> None:
    """The box must never see test labels, and must have the three splits."""
    for split in ("train", "valid", "test"):
        coco = json.loads((raw / split / "_annotations.coco.json").read_text())
        if not coco["images"]:
            sys.exit(f"{split}: no images")
        missing = [i["file_name"] for i in coco["images"] if not (raw / split / i["file_name"]).is_file()]
        if missing:
            sys.exit(f"{split}: {len(missing)} images missing, e.g. {missing[0]}")
        if split == "test" and coco["annotations"]:
            sys.exit(f"test labels present ({len(coco['annotations'])} boxes): refusing to run")
        if split != "test" and not coco["annotations"]:
            sys.exit(f"{split}: no annotations")
        extra = [p.name for p in (raw / split).glob("*.json") if p.name != "_annotations.coco.json"]
        if split == "test" and extra:
            sys.exit(f"unexpected files in test: {extra}")
        say(f"{split}: {len(coco['images'])} images, {len(coco['annotations'])} boxes")


# --- heartbeat, sanity, steps ----------------------------------------------------


def read_log(path: Path) -> list[dict[str, Any]]:
    """train.py's JSON lines; a half-written last line is skipped."""
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def sanity_problem(rows: list[dict[str, Any]]) -> str | None:
    """Every val metric must be a finite number in [0, 1], and the loss must stay finite."""
    skipped = sum(row.get("event") == "nonfinite" for row in rows)
    if skipped >= MAX_NONFINITE:
        return f"{skipped} training steps had a non-finite loss"
    for row in rows:
        if row.get("event") != "val":
            continue
        for key in ("map", "map50"):
            v = row.get(key)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1:
                return f"val {key} out of range at epoch {row.get('ep')}: {v!r}"
    return None


def usd_so_far(job: dict[str, Any], now: float) -> float:
    return round((now - started_at()) / 3600 * float(job["usd_per_hour"]), 3)


def heartbeat(stage: str, log: Path | None = None) -> None:
    """Write run/heartbeat.json and upload it. A failed upload never stops the run."""
    job, now = spec(), time.time()
    rows = read_log(log or workdir() / "train_out" / "train_log.jsonl")
    epochs = [r["ep"] for r in rows if "ep" in r]
    vals = [r for r in rows if r.get("event") == "val"]
    beat = {
        "run_id": job["run_id"],
        "time": round(now),
        "stage": stage,
        "epoch": epochs[-1] if epochs else None,
        "last_val": {k: vals[-1].get(k) for k in ("ep", "map", "map50")} if vals else None,
        "hours": round((now - started_at()) / 3600, 3),
        "usd_so_far": usd_so_far(job, now),
        "ttl_seconds": job["ttl_seconds"],
    }
    path = run_dir() / "heartbeat.json"
    path.write_text(json.dumps(beat))
    retry("heartbeat upload", lambda: upload(path, job["urls"]["heartbeat"]), now, pause=0)


def kill_group(proc: subprocess.Popen[bytes]) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=20)
            return
        except subprocess.TimeoutExpired:
            continue


def step(name: str, cmd: list[str], sanity_log: Path | None) -> int:
    """Run one stage under the work deadline (TTL minus the time kept for uploading)."""
    job = spec()
    deadline = started_at() + job["ttl_seconds"] - job["reserve_seconds"]
    every = float(job["heartbeat_seconds"])
    poll = min(every, float(os.environ.get("FFM_POLL_SECONDS", "30")))
    if time.time() >= deadline:
        reason(f"TTL: no time left to start {name}")
        return EXIT_DEADLINE
    say(f"step {name}: {' '.join(cmd)}")
    heartbeat(name, sanity_log)
    last = time.time()
    with (run_dir() / f"{name}.log").open("ab") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
        while True:
            try:
                rc: int | None = proc.wait(timeout=max(0.05, min(poll, deadline - time.time())))
            except subprocess.TimeoutExpired:
                rc = None
            problem = sanity_problem(read_log(sanity_log)) if sanity_log else None
            if problem:
                kill_group(proc)
                reason(f"sanity: {problem}")
                return EXIT_SANITY
            if rc is not None:
                break
            if time.time() >= deadline:
                kill_group(proc)
                reason(f"TTL: {name} still running at the work deadline")
                return EXIT_DEADLINE
            if time.time() - last >= every:
                heartbeat(name, sanity_log)
                last = time.time()
    heartbeat(name, sanity_log)
    if rc:
        tail = (run_dir() / f"{name}.log").read_text(errors="replace")[-800:]
        reason(f"{name} exited {rc}: {tail}")
    return rc if rc >= 0 else 128 - rc


# --- finish ------------------------------------------------------------------------


def gpu_name() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def write_meta(status: str, why: str | None) -> None:
    job, now = spec(), time.time()
    out = workdir() / "train_out"
    selection = out / "best" / "selection.json"
    meta = {
        **{k: v for k, v in job.items() if k != "urls"},
        "status": status,
        "reason": why,
        "box_hours": round((now - started_at()) / 3600, 3),
        "cost_usd_estimate": usd_so_far(job, now),
        "gpu": gpu_name(),
        "selection": json.loads(selection.read_text()) if selection.is_file() else None,
        "test_labels_on_box": False,
        "scored": False,  # the harvester scores valid.json and test.json
    }
    (run_dir() / "meta.json").write_text(json.dumps(meta, indent=2))


def pack(run_id: str) -> Path:
    """The run folder plus the training logs, as one object."""
    out = workdir() / "train_out"
    for path in (out / "train_log.jsonl", out / "best" / "selection.json"):
        if path.is_file():
            shutil.copy2(path, run_dir() / path.name)
    tar = workdir() / "run.tar.gz"
    with tarfile.open(tar, "w:gz") as t:
        t.add(run_dir(), arcname=run_id)
    return tar


def required_outputs() -> list[Path]:
    best = workdir() / "train_out" / "best"
    return [run_dir() / "valid.json", run_dir() / "test.json", best / "selection.json"]


def finish(exit_code: int, hard_stop: bool) -> int:
    """Upload checkpoint and run folder, then the marker. DONE only if all of it landed."""
    if (workdir() / "finished").exists():
        return 0
    job = spec()
    end = started_at() + job["ttl_seconds"] - 60
    if hard_stop:
        # The guard is about to destroy the box: one attempt each, no checkpoint.
        end = time.time()
        reason("hard stop: TTL reached")
    elif exit_code:
        reason(f"runner exited {exit_code}")
    missing = [p.name for p in required_outputs() if not p.is_file()]
    if missing and not (run_dir() / "reason.txt").exists():
        reason(f"missing outputs: {', '.join(missing)}")

    checksums: dict[str, str] = {}
    best = workdir() / "train_out" / "best"
    if best.is_dir() and not hard_stop:
        ckpt = workdir() / "best.tar"
        with tarfile.open(ckpt, "w") as t:
            t.add(best, arcname="best")
        checksums["best.tar"] = sha256(ckpt)
        if not retry("checkpoint upload", lambda: upload(ckpt, job["urls"]["checkpoint"]), end):
            reason("checkpoint upload failed")

    def current() -> tuple[str, str | None]:
        path = run_dir() / "reason.txt"
        return ("FAILED", path.read_text()) if path.exists() else ("DONE", None)

    write_meta(*current())
    heartbeat("upload")
    tar = pack(job["run_id"])
    checksums["run.tar.gz"] = sha256(tar)
    if not retry("run folder upload", lambda: upload(tar, job["urls"]["run"]), end):
        reason("run folder upload failed")

    status, why = current()
    marker = workdir() / status
    marker.write_text(
        json.dumps(
            {
                "run_id": job["run_id"],
                "status": status,
                "reason": why,
                "commit": job["commit"],
                "cost_usd_estimate": usd_so_far(job, time.time()),
                "sha256": checksums,
            }
        )
    )
    url = job["urls"][status.lower()]
    if not retry(f"{status} upload", lambda: upload(marker, url), end):
        return 1
    (workdir() / "finished").write_text(status)
    say(f"{status}" + (f": {why}" if why else ""))
    return 0 if status == "DONE" else 1


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    command: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, command = argv[:cut], argv[cut + 1 :]
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="verb", required=True)
    g = sub.add_parser("get")
    g.add_argument("url_key")
    g.add_argument("dest", type=Path)
    g.add_argument("--sha256-key")
    sub.add_parser("field").add_argument("key")
    sub.add_parser("check-data").add_argument("raw", type=Path)
    sub.add_parser("beat").add_argument("stage")
    s = sub.add_parser("step")
    s.add_argument("name")
    s.add_argument("--sanity", type=Path)
    f = sub.add_parser("finish")
    f.add_argument("--exit-code", type=int, default=0)
    f.add_argument("--hard-stop", action="store_true")
    a = ap.parse_args(argv)

    if a.verb == "get":
        url = spec()["urls"][a.url_key]
        if not retry(f"download {a.url_key}", lambda: download(url, a.dest), time.time() + 600):
            reason(f"download failed: {a.url_key}")
            return 1
        if a.sha256_key and sha256(a.dest) != spec()[a.sha256_key]:
            reason(f"checksum mismatch: {a.url_key}")
            return 1
    elif a.verb == "field":
        value = spec()[a.key]
        print("\n".join(map(str, value)) if isinstance(value, list) else value)
    elif a.verb == "check-data":
        try:
            check_data(a.raw)
        except SystemExit as e:
            reason(f"data: {e}")
            return 1
    elif a.verb == "beat":
        heartbeat(a.stage)
    elif a.verb == "step":
        return step(a.name, command, a.sanity)
    else:
        return finish(a.exit_code, a.hard_stop)
    return 0


if __name__ == "__main__":
    sys.exit(main())
