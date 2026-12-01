"""The launcher against fake `gcloud` and `vastai` commands. Nothing leaves this machine.

The dress rehearsal goes all the way: `--go` signs (file://) URLs and "rents" a box,
and the fake vastai runs the exact onstart command the real one would receive.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path

import launch
import monitor
import pytest
import stage_data
from conftest import FAKE_PREDICT, FAKE_TRAIN, Api, kill_guard

REPO = Path(__file__).resolve().parents[1]

FAKE_GCLOUD = """#!{python}
import json, os, shutil, sys
from pathlib import Path
root = Path(os.environ["FAKE_ROOT"])
args = sys.argv[1:]
with (root / "calls.log").open("a") as f:
    f.write(json.dumps(["gcloud", *args]) + "\\n")
def local(uri):
    return root / "gcs" / uri.removeprefix("gs://")
if args[:2] == ["storage", "cp"]:
    dest = local(args[-1])
    for src in args[2:-1]:
        target = dest / Path(src).name if args[-1].endswith("/") else dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, target)
elif args[:2] == ["storage", "cat"]:
    p = local(args[2])
    if not p.is_file():
        sys.exit("not found")
    sys.stdout.write(p.read_text())
elif args[:2] == ["storage", "sign-url"]:
    print(json.dumps([{{"signed_url": local(args[2]).as_uri()}}]))
else:
    sys.exit("unexpected gcloud call")
"""

FAKE_VASTAI = """#!{python}
import json, os, subprocess, sys
from pathlib import Path
root = Path(os.environ["FAKE_ROOT"])
args = sys.argv[1:]
with (root / "calls.log").open("a") as f:
    f.write(json.dumps(["vastai", *args]) + "\\n")
if args[:2] == ["search", "offers"]:
    print(json.dumps([
        {{"id": 2, "gpu_name": "RTX A6000", "dph_total": 0.60, "inet_down_cost": 0.01, "geolocation": "US"}},
        {{"id": 1, "gpu_name": "RTX A6000", "dph_total": 0.45, "inet_down_cost": 0.01, "geolocation": "US"}},
        {{"id": 3, "gpu_name": "RTX A6000", "dph_total": 9.00, "geolocation": "US"}},
    ]))
elif args[:2] == ["set", "api-key"]:
    (root / "key").write_text(args[2])
elif args[:2] == ["show", "user"]:
    ok = (root / "key").read_text() == "good"
    print(json.dumps({{"credit": 12.5}} if ok else {{"error": True, "msg": "Invalid user key"}}))
elif args[:2] == ["show", "instances"]:
    rented = root / "rented.json"
    if (root / "blind").exists():
        sys.exit("api error")
    gone = os.environ.get("FAKE_BOOT") == "yes" and list(root.glob("gcs/bkt/runs/*/DONE"))
    listed = rented.exists() and not gone
    print(rented.read_text() if listed else os.environ.get("FAKE_INSTANCES", "[]"))
elif args[:2] == ["create", "instance"]:
    if os.environ.get("FAKE_BOOT") == "yes":
        label = args[args.index("--label") + 1]
        (root / "rented.json").write_text(json.dumps([{{"id": 777, "label": label}}]))
    if os.environ.get("FAKE_BOOT") in ("stuck", "blind"):
        label = args[args.index("--label") + 1]
        spec = next((root / "gcs/bkt/runs").iterdir())
        (spec / "heartbeat.json").write_text("{{}}")
        (spec / "DONE").write_text(json.dumps({{"status": "DONE"}}))
        if os.environ["FAKE_BOOT"] == "blind":
            (root / "blind").write_text("")
        (root / "rented.json").write_text(json.dumps([{{"id": 777, "label": label}}]))
    if os.environ.get("FAKE_BOOT") == "garbled":
        label = args[args.index("--label") + 1]
        (root / "rented.json").write_text(json.dumps([{{"id": 778, "label": label}}]))
        sys.exit(print("<html>502</html>"))
    if os.environ.get("FAKE_BOOT") == "yes":
        onstart = args[args.index("--onstart-cmd") + 1].replace("/root/", str(root) + "/")
        key, _, url = args[args.index("--env") + 1].removeprefix("-e ").partition("=")
        env = dict(os.environ, **{{key: url}}, FFM_WORKDIR=str(root / "box"), FFM_PY=sys.executable,
                   CONTAINER_ID="777", CONTAINER_API_KEY="k")
        subprocess.run(["sh", "-c", onstart], env=env, check=True)
    print(json.dumps({{"success": True, "new_contract": 777}}))
elif args[:2] == ["destroy", "instance"]:
    pass
else:
    sys.exit("unexpected vastai call")
"""


class World:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.repo = root / "repo"

    def git(self, *args: str) -> str:
        cmd = ["git", "-c", "user.email=t@example.com", "-c", "user.name=t", "-c", "commit.gpgsign=false"]
        return subprocess.run([*cmd, *args], cwd=self.repo, check=True, capture_output=True, text=True).stdout

    def calls(self, tool: str | None = None) -> list[list[str]]:
        log = self.root / "calls.log"
        rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
        return [r for r in rows if tool in (None, r[0])]

    def verbs(self) -> list[str]:
        return [" ".join(c[:3]) for c in self.calls()]


@pytest.fixture
def world(tmp_path: Path, raw: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    w = World(tmp_path)
    for part in ("jobs", "common"):
        shutil.copytree(REPO / part, w.repo / part, ignore=shutil.ignore_patterns("__pycache__"))
    (w.repo / "models/mmgdino").mkdir(parents=True)
    (w.repo / "models/mmgdino/train.py").write_text(FAKE_TRAIN)
    (w.repo / "models/mmgdino/predict.py").write_text(FAKE_PREDICT)
    job_file = w.repo / "jobs/mmgdino_peft.json"
    job = json.loads(job_file.read_text()) | {"deps": [], "heartbeat_seconds": 0.2}
    job_file.write_text(json.dumps(job))
    subprocess.run(["git", "init", "-q", "--bare", str(tmp_path / "origin.git")], check=True)
    w.git("init", "-q")
    w.git("add", "-A")
    w.git("commit", "-qm", "code")
    w.git("remote", "add", "origin", str(tmp_path / "origin.git"))

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in (("gcloud", FAKE_GCLOUD), ("vastai", FAKE_VASTAI)):
        (bin_dir / name).write_text(body.format(python=sys.executable))
        (bin_dir / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_ROOT", str(tmp_path))
    monkeypatch.setenv("FFM_HOME", str(tmp_path / "ffm-home"))  # never the real record
    monkeypatch.setenv("FFM_POLL_SECONDS", "0.1")
    monkeypatch.setenv("FFM_RETRY_SECONDS", "0.1")
    for key in ("FFM_GCS", "FFM_SIGNER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(launch, "REPO", w.repo)

    stage_data.build(raw, tmp_path / "staged")
    data = tmp_path / "gcs/bkt/data" / stage_data.DEFAULT_NAME
    data.mkdir(parents=True)
    for f in ("data.tar.gz", "manifest.json"):
        shutil.copy(tmp_path / "staged" / f, data / f)
    yield w
    kill_guard(tmp_path / "box")


GO = ["--seed", "3", "--go", "--gcs", "gs://bkt", "--signer", "sa@p.iam.gserviceaccount.com"]


def test_dry_run_only_reads(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert launch.main(["--seed", "3"]) == 0
    assert world.verbs() == ["vastai search offers"]
    out = capsys.readouterr().out
    assert "DRY RUN" in out and "NOT PUSHED" in out
    assert "offer   1 " in out  # the cheapest offer under the price cap
    assert "ceiling $1.90" in out  # 4 h x $0.45 + 10 GB x $0.01


def test_go_refuses_an_unpushed_commit(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert launch.main(GO) == 2
    assert "not on origin" in capsys.readouterr().err
    assert world.calls() == []


def test_go_needs_the_bucket_and_signer(world: World) -> None:
    assert launch.main(["--seed", "3", "--go"]) == 2
    assert world.calls() == []


def test_go_refuses_a_second_copy_of_a_running_job(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_INSTANCES", json.dumps([{"id": 5, "label": "ffm-job-mmgdino-peft-s3"}]))
    assert launch.main(GO) == 2
    assert "vastai create instance" not in world.verbs()


def test_go_refuses_a_bundle_with_test_labels(world: World) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    manifest = world.root / "gcs/bkt/data" / stage_data.DEFAULT_NAME / "manifest.json"
    data = json.loads(manifest.read_text())
    data["splits"]["test"]["annotations"] = 3
    manifest.write_text(json.dumps(data))
    assert launch.main(GO) == 2
    assert "vastai create instance" not in world.verbs()


def test_a_box_that_never_reports_is_destroyed(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    assert launch.main([*GO, "--boot-wait-min", "0.01"]) == 2
    assert ["vastai", "destroy", "instance", "777", "-y"] in world.calls("vastai")
    assert "no heartbeat" in capsys.readouterr().err


def test_a_garbled_rent_reply_leaves_no_box_behind(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "garbled")
    assert launch.main(GO) == 2
    assert ["vastai", "destroy", "instance", "778", "-y"] in world.calls("vastai")


def test_smoke_is_a_short_run_of_every_step(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    assert launch.main(["--seed", "3", "--smoke"]) == 0
    out = capsys.readouterr().out
    spec = json.loads(out.split("job spec: ")[1])
    assert spec["train_args"][-2:] == ["--epochs", "2"], "the later flag wins in argparse"
    assert spec["ttl_seconds"] == 3600 and spec["run_id"].startswith("mmgdino-peft-s3-smoke-")


def test_dress_rehearsal_launch_to_done_to_destroy(
    world: World, api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "yes")
    monkeypatch.setenv("FFM_VAST_API", api.url)

    assert launch.main(GO) == 0

    end = time.time() + 60
    while time.time() < end and "DELETE" not in api.methods():
        time.sleep(0.2)
    [run_dir] = (world.root / "gcs/bkt/runs").iterdir()
    done = json.loads((run_dir / "DONE").read_text())
    assert done["status"] == "DONE" and done["commit"] == world.git("rev-parse", "HEAD").strip()
    assert {p.name for p in run_dir.iterdir()} >= {"best.tar", "run.tar.gz", "heartbeat.json", "job.json"}
    assert api.requests[0][:2] == ("DELETE", "/instances/777/")
    assert "vastai destroy instance" not in world.verbs(), "the box removes itself"
    assert monitor.recorded()[777]["ttl_seconds"] == 14400  # the monitor will know this box

    signed = [c for c in world.calls("gcloud") if c[2] == "sign-url"]
    verbs = {c[3].rsplit("/", 1)[1]: c[4] for c in signed}
    assert verbs["data.tar.gz"] == verbs["job.json"] == verbs["code.tar.gz"] == "--http-verb=GET"
    assert verbs["DONE"] == "--http-verb=PUT"
    assert all("--duration=18000s" in c for c in signed)  # TTL + 1 h


def first_run(world: World, step: str, answer: str) -> subprocess.CompletedProcess[str]:
    config = world.root / "ffm.env"
    config.write_text("FFM_GCS=gs://bkt\nFFM_SIGNER=sa@p.iam.gserviceaccount.com\nFFM_GCS_REGION=r\n")
    env = dict(os.environ, FFM_CONFIG=str(config), FFM_PYTHON=sys.executable)
    cmd = ["bash", str(world.repo / "jobs/first_run.sh"), step]
    return subprocess.run(cmd, env=env, input=answer, capture_output=True, text=True, timeout=90, check=False)


@pytest.mark.skipif(not shutil.which("uv"), reason="needs uv")
@pytest.mark.parametrize(
    ("key", "code", "says"), [("good", 0, "credit: $12.50"), ("bad", 1, "rejected the key")]
)
def test_first_run_key_step_through_uv(world: World, key: str, code: int, says: str) -> None:
    # No FFM_PYTHON: the script has to drive the real uv, as it does on the mini.
    env = {k: v for k, v in os.environ.items() if k != "FFM_PYTHON"}
    done = subprocess.run(
        ["bash", str(world.repo / "jobs/first_run.sh"), "key"],
        env=env, input=key + "\n", capture_output=True, text=True, timeout=90, check=False,
    )  # fmt: skip
    assert done.returncode == code, done.stdout + done.stderr
    assert says in done.stdout + done.stderr


def test_first_run_shows_the_rental_while_it_waits(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "stuck")
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)
    config = world.root / "ffm.env"
    config.write_text("FFM_GCS=gs://bkt\nFFM_SIGNER=sa@p.iam.gserviceaccount.com\nFFM_GCS_REGION=r\n")
    env = dict(os.environ, FFM_CONFIG=str(config), FFM_PYTHON=sys.executable)
    cmd = ["bash", str(world.repo / "jobs/first_run.sh"), "smoke"]
    run = subprocess.Popen(
        cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True
    )
    try:
        assert run.stdin and run.stdout
        run.stdin.write(b"smoke\n")
        run.stdin.close()
        seen = b""
        end = time.time() + 30
        while b"waiting for its first heartbeat" not in seen and time.time() < end:
            if select.select([run.stdout], [], [], 1)[0]:
                seen += os.read(run.stdout.fileno(), 4096)
        assert b"rented instance 777" in seen and run.poll() is None
    finally:
        os.killpg(run.pid, signal.SIGKILL)
        run.wait()


def test_first_run_rents_nothing_without_the_typed_word(world: World) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    done = first_run(world, "smoke", "yes\n")
    assert done.returncode == 1 and "nothing rented" in done.stderr
    assert "vastai create instance" not in world.verbs()


def test_first_run_smoke_goes_to_done(world: World, api: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "yes")
    monkeypatch.setenv("FFM_VAST_API", api.url)
    done = first_run(world, "smoke", "smoke\n")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "no ffm-job instance left" in done.stdout and "smoke run: DONE" in done.stdout


def test_first_run_never_gives_a_false_all_clear(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "blind")
    done = first_run(world, "full", "full\n")
    assert done.returncode == 1 and "cannot list" in done.stdout
    assert "no ffm-job instance left" not in done.stdout


def test_first_run_shouts_when_a_box_is_left(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.git("push", "-q", "origin", "HEAD:main")
    monkeypatch.setenv("FAKE_BOOT", "stuck")
    done = first_run(world, "full", "full\n")
    assert done.returncode == 1 and "STILL BILLING" in done.stderr


def test_onstart_fits_vast_and_decodes_to_valid_scripts(tmp_path: Path) -> None:
    settings = {
        "FFM_PROVIDER": "vast",
        "FFM_TTL_SECONDS": "14400",
    }
    script = launch.boot_script(
        settings, (REPO / "jobs/destroy.py").read_text(), (REPO / "jobs/bootstrap.sh").read_text()
    )
    assert len(launch.onstart_command(script)) <= launch.ONSTART_LIMIT - 500, "keep room to grow"
    path = tmp_path / "boot.sh"
    path.write_text(script)
    subprocess.run(["bash", "-n", str(path)], check=True)
    embedded = script.split("<<'FFM_EOF'\n")[1].split("\nFFM_EOF\n")[0]
    compile(embedded, "destroy.py", "exec")


def test_oversized_onstart_is_refused() -> None:
    with pytest.raises(launch.LaunchError, match="4048"):
        launch.onstart_command(os.urandom(5000).hex())
