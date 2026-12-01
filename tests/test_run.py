"""The whole box sequence, for real: onstart script -> bootstrap -> runner -> destroy.

Only the GPU scripts are stand-ins and "signed URLs" are file:// paths. prepare_data,
the runner, the heartbeat, the checks, the uploads and the hard stop are the shipped code.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import box
import launch
import pytest
import stage_data
from conftest import FAKE_PREDICT, FAKE_TRAIN, kill_guard

REPO = Path(__file__).resolve().parents[1]


@dataclass
class Run:
    root: Path
    spec: dict[str, Any]

    @property
    def work(self) -> Path:
        return self.root / "box"

    @property
    def bucket(self) -> Path:
        return self.root / "bucket"

    def marker(self, name: str) -> dict[str, Any] | None:
        path = self.bucket / name
        return json.loads(path.read_text()) if path.is_file() else None

    def uploaded(self) -> dict[str, bytes]:
        """The run folder as it landed in the bucket: file name -> content."""
        with tarfile.open(self.bucket / "run.tar.gz") as t:
            return {
                Path(m.name).name: t.extractfile(m).read()  # type: ignore[union-attr]
                for m in t.getmembers()
                if m.isfile()
            }

    def command(self) -> tuple[list[str], dict[str, str]]:
        (self.root / "job.json").write_text(json.dumps(self.spec))
        settings = {
            "FFM_PROVIDER": "local",
            "FFM_TTL_SECONDS": str(self.spec["ttl_seconds"]),
        }
        script = launch.boot_script(
            settings, (REPO / "jobs/destroy.py").read_text(), (REPO / "jobs/bootstrap.sh").read_text()
        )
        (self.root / "onstart.sh").write_text(script)
        env = {
            **os.environ,
            "FFM_WORKDIR": str(self.work),
            "FFM_SPEC_URL": (self.root / "job.json").as_uri(),
            "FFM_PY": sys.executable,
            "FFM_POLL_SECONDS": "0.1",
            "FFM_RETRY_SECONDS": "0.1",
        }
        return ["bash", str(self.root / "onstart.sh")], env

    def go(self, train: str = "ok") -> subprocess.CompletedProcess[str]:
        cmd, env = self.command()
        env["FAKE_TRAIN"] = train
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=90, check=False)


@pytest.fixture
def run(tmp_path: Path, raw: Path) -> Iterator[Run]:
    bucket = tmp_path / "bucket"
    bucket.mkdir()
    manifest = stage_data.build(raw, tmp_path / "staged")
    shutil.copy(tmp_path / "staged" / "data.tar.gz", bucket / "data.tar.gz")

    code = tmp_path / "code"
    for part in ("jobs", "common"):
        shutil.copytree(REPO / part, code / part, ignore=shutil.ignore_patterns("__pycache__"))
    (code / "models/mmgdino").mkdir(parents=True)
    (code / "models/mmgdino/train.py").write_text(FAKE_TRAIN)
    (code / "models/mmgdino/predict.py").write_text(FAKE_PREDICT)
    with tarfile.open(bucket / "code.tar.gz", "w:gz") as t:
        for part in ("jobs", "common", "models"):
            t.add(code / part, arcname=part)

    names = {k: obj for k, (obj, _) in launch.OBJECTS.items()} | {"data": "data.tar.gz"}
    spec = {
        "run_id": "mmgdino-peft-s3-test",
        "slug": "mmgdino",
        "arm": "peft",
        "seed": 3,
        "mode": "full",
        "commit": "0" * 40,
        "code_sha256": box.sha256(bucket / "code.tar.gz"),
        "data_sha256": manifest["sha256"],
        "train_args": ["--epochs", "40", "--bs", "4", "--accum", "1"],
        "deps": [],
        "ttl_seconds": 120,
        "reserve_seconds": 30,
        "heartbeat_seconds": 0.2,
        "usd_per_hour": 0.5,
        "urls": {k: (bucket / v).as_uri() for k, v in names.items()},
    }
    r = Run(tmp_path, spec)
    yield r
    kill_guard(r.work)


def destroyed(run: Run) -> bool:
    return (run.work / "DESTROYED").is_file()


def test_run_reaches_done_and_destroys_the_box(run: Run) -> None:
    run.go()

    done = run.marker("DONE")
    assert done and done["status"] == "DONE" and done["reason"] is None
    assert run.marker("FAILED") is None
    assert destroyed(run)
    files = run.uploaded()
    assert {"valid.json", "test.json", "meta.json", "train_log.jsonl", "train.log", "runner.log"} <= set(
        files
    )
    meta = json.loads(files["meta.json"])
    assert meta["status"] == "DONE" and meta["seed"] == 3 and meta["test_labels_on_box"] is False
    assert "urls" not in meta
    assert box.sha256(run.bucket / "best.tar") == done["sha256"]["best.tar"]
    assert box.sha256(run.bucket / "run.tar.gz") == done["sha256"]["run.tar.gz"]
    beat = json.loads((run.bucket / "heartbeat.json").read_text())
    assert beat["epoch"] == 2 and beat["last_val"]["map"] == 0.62 and beat["usd_so_far"] >= 0


def test_the_box_never_holds_test_labels(run: Run) -> None:
    run.go()
    for path in run.work.rglob("_annotations.coco.json"):
        if path.parent.name == "test":
            assert json.loads(path.read_text())["annotations"] == []


@pytest.mark.parametrize(
    ("train", "why"),
    [("crash", "CUDA out of memory"), ("badmap", "sanity: val map out of range")],
)
def test_bad_training_fails_with_the_reason_and_destroys(run: Run, train: str, why: str) -> None:
    started = time.time()
    run.go(train)
    failed = run.marker("FAILED")
    assert failed and why in failed["reason"]
    assert run.marker("DONE") is None
    assert destroyed(run)
    assert "test.json" not in run.uploaded()
    assert time.time() - started < 25, "a bad val metric must stop training, not wait for it"


def test_work_deadline_stops_training_and_still_uploads(run: Run) -> None:
    run.spec.update(ttl_seconds=60, reserve_seconds=56)
    run.go("hang")
    failed = run.marker("FAILED")
    assert failed and "TTL" in failed["reason"]
    assert destroyed(run)
    assert "train_log.jsonl" in run.uploaded()


def test_hard_stop_fires_even_when_the_runner_does_not(run: Run) -> None:
    # A negative reserve disables the runner's own deadline: only the guard is left.
    run.spec.update(ttl_seconds=5, reserve_seconds=-600)
    cmd, env = run.command()
    env |= {"FAKE_TRAIN": "hang", "FAKE_HANG": "40"}
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL)
    try:
        end = time.time() + 25
        while time.time() < end and not destroyed(run):
            time.sleep(0.2)
        assert destroyed(run)
        failed = run.marker("FAILED")
        assert failed and "hard stop" in failed["reason"]
    finally:
        for log in (run.work / "run").glob("train.log"):
            subprocess.run(["pkill", "-f", str(log.parents[1] / "code")], check=False)
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


@pytest.mark.parametrize(("key", "why"), [("data_sha256", "checksum mismatch: data"), ("code_sha256", None)])
def test_wrong_checksum_never_trains(run: Run, key: str, why: str | None) -> None:
    run.spec[key] = "0" * 64
    run.go()
    assert destroyed(run)
    assert run.marker("DONE") is None
    assert not (run.work / "train_out" / "train_log.jsonl").exists()
    if why:  # with bad code there is nothing trustworthy to report with
        failed = run.marker("FAILED")
        assert failed and why in failed["reason"]


def test_bundle_with_test_labels_is_refused(run: Run, raw: Path) -> None:
    bundle = run.bucket / "data.tar.gz"
    with tarfile.open(bundle, "w:gz") as t:
        for split in ("train", "valid", "test"):
            t.add(raw / split, arcname=split)  # unstripped
    run.spec["data_sha256"] = box.sha256(bundle)
    run.go()
    failed = run.marker("FAILED")
    assert failed and "test labels present" in failed["reason"]
    assert destroyed(run)


def test_unreachable_spec_still_destroys(run: Run) -> None:
    cmd, env = run.command()
    (run.root / "job.json").unlink()
    subprocess.run(cmd, env=env, capture_output=True, timeout=60, check=False)
    assert destroyed(run)


def test_a_restarted_box_destroys_itself_without_training(run: Run) -> None:
    run.work.mkdir()
    (run.work / "started").write_text(str(time.time()))
    run.go()
    assert destroyed(run)
    assert not (run.work / "code").exists()


def test_done_is_not_written_when_an_upload_fails(run: Run) -> None:
    blocker = run.root / "not_a_dir"
    blocker.write_text("")
    run.spec["urls"]["checkpoint"] = (blocker / "best.tar").as_uri()
    run.spec.update(ttl_seconds=62, reserve_seconds=10)  # uploads give up 60 s before the TTL
    run.go()
    failed = run.marker("FAILED")
    assert failed and "checkpoint upload failed" in failed["reason"]
    assert run.marker("DONE") is None
    assert destroyed(run)


def test_stage_data_withholds_labels_and_extra_files(raw: Path, tmp_path: Path) -> None:
    manifest = stage_data.build(raw, tmp_path / "out")
    assert manifest["test_annotations_withheld"] == 2
    with tarfile.open(tmp_path / "out" / "data.tar.gz") as t:
        names = t.getnames()
        member = t.extractfile("test/_annotations.coco.json")
        assert member
        test = json.load(io.TextIOWrapper(member))
    assert test["annotations"] == [] and len(test["images"]) == 2
    assert not any("README" in n for n in names)
    assert json.loads((raw / "test/_annotations.coco.json").read_text())["annotations"], "source untouched"
