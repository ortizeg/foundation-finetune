"""The pieces in isolation: destroy calls, sanity rules, signed-URL transfers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import box
import destroy
import pytest
from conftest import Api


@pytest.fixture
def vast(api: Api, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Api:
    for key, value in {
        "FFM_PROVIDER": "vast",
        "FFM_VAST_API": api.url,
        "FFM_RETRY_SECONDS": "0",
        "FFM_WORKDIR": str(tmp_path),
        "CONTAINER_ID": "123",
        "CONTAINER_API_KEY": "instance-key",
    }.items():
        monkeypatch.setenv(key, value)
    return api


def test_destroy_deletes_this_instance_with_its_own_key(vast: Api) -> None:
    destroy.destroy()
    [(method, path, headers, _)] = vast.requests
    assert (method, path) == ("DELETE", "/instances/123/")
    assert headers["authorization"] == "Bearer instance-key"


def test_destroy_retries_until_it_works(vast: Api) -> None:
    vast.replies = [(500, {}), (429, {}), (200, {"success": False})]
    destroy.destroy()
    assert vast.methods() == ["DELETE"] * 4


def test_an_instance_already_gone_counts_as_destroyed(vast: Api) -> None:
    vast.replies = [(404, {})]
    destroy.destroy()
    assert vast.methods() == ["DELETE"]


def test_repeated_failure_also_asks_for_a_stop(vast: Api) -> None:
    vast.replies = [(403, {})] * (destroy.STOP_AFTER + 1)
    destroy.destroy()
    assert vast.methods()[destroy.STOP_AFTER] == "PUT"
    assert json.loads(vast.requests[destroy.STOP_AFTER][3]) == {"state": "stopped"}
    assert vast.methods()[-1] == "DELETE"


def test_destroy_without_credentials_reports_failure(vast: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CONTAINER_API_KEY")
    assert destroy.destroy_once() is False
    assert vast.requests == []


@pytest.mark.parametrize("value", [-1.0, 1.2, math.nan, math.inf, None, "0.5"])
def test_sanity_rejects_a_metric_outside_0_1(value: Any) -> None:
    problem = box.sanity_problem([{"event": "val", "ep": 2, "map": value, "map50": 0.5}])
    assert problem and "map" in problem


def test_sanity_accepts_real_metrics_and_ignores_the_done_row() -> None:
    rows = [
        {"event": "val", "ep": 2, "map": 0.0, "map50": 1.0},
        {"event": "done", "best_map": -1.0},
    ]
    assert box.sanity_problem(rows) is None


def test_sanity_stops_a_run_whose_loss_stays_non_finite() -> None:
    row = {"event": "nonfinite", "ep": 1}
    assert box.sanity_problem([row] * (box.MAX_NONFINITE - 1)) is None
    assert box.sanity_problem([row] * box.MAX_NONFINITE)


def test_half_written_log_line_is_skipped(tmp_path: Path) -> None:
    log = tmp_path / "train_log.jsonl"
    log.write_text('{"event": "epoch", "ep": 1}\n{"event": "va')
    assert box.read_log(log) == [{"event": "epoch", "ep": 1}]


def test_upload_puts_the_file_with_the_signed_content_type(api: Api, tmp_path: Path) -> None:
    src = tmp_path / "f"
    src.write_bytes(b"payload")
    box.upload(src, f"{api.url}/bucket/run.tar.gz?X-Goog-Signature=abc")
    [(method, path, headers, body)] = api.requests
    assert method == "PUT" and path.endswith("Signature=abc") and body == b"payload"
    assert headers["content-type"] == box.CONTENT_TYPE


def test_retry_never_prints_the_signed_url(
    api: Api, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    api.replies = [(403, {})]
    url = f"{api.url}/o?X-Goog-Signature=SECRET"
    assert not box.retry("upload", lambda: box.download(url, tmp_path / "d"), 0, pause=0)
    out = capsys.readouterr().out
    assert "HTTP 403" in out and "SECRET" not in out


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_check_data_refuses_a_missing_image(raw: Path, split: str) -> None:
    coco = json.loads((raw / "test/_annotations.coco.json").read_text())
    (raw / "test/_annotations.coco.json").write_text(json.dumps({**coco, "annotations": []}))
    (raw / split / f"{split}-0.jpg").unlink()
    with pytest.raises(SystemExit, match="images missing"):
        box.check_data(raw)
