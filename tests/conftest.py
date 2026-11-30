"""Fixtures: a tiny dataset, stand-ins for the GPU scripts, and a fake vast.ai API."""

from __future__ import annotations

import contextlib
import json
import os
import signal
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

CATEGORIES = ["basketball", "player", "ball", "referee", "rim", "number"]

# Stand-ins for models/mmgdino/{train,predict}.py: same arguments and files, no GPU.
# FAKE_TRAIN picks the behaviour.
FAKE_TRAIN = """
import argparse, json, os, sys, time
from pathlib import Path
ap = argparse.ArgumentParser()
for name in ("--arm", "--seed", "--data", "--out", "--epochs", "--bs", "--accum"):
    ap.add_argument(name)
a = ap.parse_args()
out = Path(a.out)
mode = os.environ.get("FAKE_TRAIN", "ok")
assert (Path(a.data) / "train" / "_annotations.coco.json").is_file()
def log(**row):
    with (out / "train_log.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\\n")
log(event="params", seed=a.seed)
log(event="epoch", ep=1)
if mode == "crash":
    sys.exit("CUDA out of memory")
if mode == "badmap":
    log(event="val", ep=2, map=-1.0, map50=-1.0)
    time.sleep(30)
if mode == "hang":
    time.sleep(float(os.environ.get("FAKE_HANG", "30")))
log(event="val", ep=2, map=0.62, map50=0.9)
(out / "best").mkdir(exist_ok=True)
(out / "best" / "selection.json").write_text(json.dumps({"epoch": 2}))
(out / "best" / "model.safetensors").write_bytes(b"weights")
"""

FAKE_PREDICT = """
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser()
for name in ("--ckpt", "--split", "--data", "--out"):
    ap.add_argument(name)
a = ap.parse_args()
coco = json.loads((Path(a.data) / a.split / "_annotations.coco.json").read_text())
if a.split == "test":
    assert coco["annotations"] == [], "test labels reached the box"
Path(a.out).write_text(json.dumps({i["file_name"]: [] for i in coco["images"]}))
"""


def make_raw(root: Path) -> Path:
    """A raw Roboflow-style export: three splits, labels in all of them."""
    for split in ("train", "valid", "test"):
        d = root / split
        d.mkdir(parents=True)
        images = [{"id": i, "file_name": f"{split}-{i}.jpg", "width": 64, "height": 36} for i in range(2)]
        for im in images:
            (d / im["file_name"]).write_bytes(b"jpg")
        anns = [{"id": i, "image_id": i, "category_id": 1, "bbox": [1, 1, 5, 5]} for i in range(2)]
        coco = {
            "images": images,
            "annotations": anns,
            "categories": [{"id": i, "name": n} for i, n in enumerate(CATEGORIES)],
        }
        (d / "_annotations.coco.json").write_text(json.dumps(coco))
    (root / "README.dataset.txt").write_text("not for the box")
    return root


@pytest.fixture
def raw(tmp_path: Path) -> Path:
    return make_raw(tmp_path / "raw_export")


class Api:
    """Records requests; answers from a queue of (status, body), then succeeds."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, str, dict[str, str], bytes]] = []
        self.replies: list[tuple[int, dict[str, Any]]] = []
        self.url = ""

    def methods(self) -> list[str]:
        return [r[0] for r in self.requests]


@pytest.fixture
def api() -> Iterator[Api]:
    state = Api()

    class Handler(BaseHTTPRequestHandler):
        def _serve(self) -> None:
            body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            headers = {k.lower(): v for k, v in self.headers.items()}
            state.requests.append((self.command, self.path, headers, body))
            status, reply = state.replies.pop(0) if state.replies else (200, {"success": True})
            data = json.dumps(reply).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_PUT = do_DELETE = _serve

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_port}"
    yield state
    server.shutdown()


def kill_guard(work: Path) -> None:
    pid = work / "guard.pid"
    if pid.is_file():
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(int(pid.read_text()), signal.SIGKILL)
