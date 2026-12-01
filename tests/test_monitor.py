"""The account monitor: its rules, and one pass against fake vast.ai and ntfy servers."""

from __future__ import annotations

import json
import plistlib
from pathlib import Path
from typing import Any

import monitor
import pytest
from conftest import Api

NOW = 1_000_000.0
HOUR = 3600.0


def box(i: int, label: str | None, age: float = HOUR, rate: float = 1.0) -> dict[str, Any]:
    return {"id": i, "label": label, "start_date": NOW - age, "dph_total": rate, "actual_status": "running"}


def ran(ago: float, ttl: float = HOUR) -> dict[str, float]:
    return {"launched": NOW - ago, "ttl_seconds": ttl}


def keys(
    instances: list[dict[str, Any]], ledger: Any = None, state: Any = None, credit: float = 50
) -> set[str]:
    return {a.key for a in monitor.check(instances, credit, ledger or {}, state or {}, NOW)[0]}


@pytest.mark.parametrize(
    ("instance", "ledger", "expected"),
    [
        (box(1, "miner"), {}, {"name:1"}),
        (box(1, None), {}, {"name:1"}),
        (box(1, "ffm-job-x"), {}, {"record:1"}),
        (box(1, "ffm-job-x", age=60), {}, set()),  # the record may not be written yet
        (box(1, "ffm-job-x"), {1: ran(HOUR)}, set()),
        (box(1, "ffm-job-x"), {1: ran(HOUR + 16 * 60)}, {"late:1"}),
        (box(1, "yxl-train"), {}, {"new:1"}),
        (box(1, "ffm-qwen"), {}, {"new:1"}),
        (box(1, "yxl-train", age=25 * HOUR), {}, {"new:1", "old:1"}),
        (box(1, "miner", age=25 * HOUR), {}, {"name:1", "old:1"}),
    ],
)
def test_machine_rules(instance: dict[str, Any], ledger: Any, expected: set[str]) -> None:
    assert keys([instance], ledger) == expected


def test_a_stopped_box_past_its_limit_is_still_reported() -> None:
    stopped = {**box(1, "ffm-job-x"), "actual_status": "exited"}
    assert keys([stopped], {1: ran(3 * HOUR)}) == {"late:1"}


@pytest.mark.parametrize(
    ("spent", "seen_rate", "flagged"),
    [
        (1.0, 1.0, False),
        (1.6, 1.0, False),
        (3.0, 1.0, True),
        (0.4, 0.0, False),
        (0.6, 0.0, True),
        (-50, 0, False),
    ],
)
def test_credit_rule(spent: float, seen_rate: float, flagged: bool) -> None:
    state = {"credit": 50.0, "at": NOW - HOUR, "seen": {"7": [seen_rate, NOW - 600]}}
    assert ("credit" in keys([], state=state, credit=50 - spent)) is flagged


def test_credit_rule_counts_a_machine_that_just_left_but_not_an_old_one() -> None:
    state = {"credit": 50.0, "at": NOW - HOUR, "seen": {"7": [10.0, NOW - 3 * HOUR]}}
    assert "credit" in keys([], state=state, credit=45)


def test_credit_rule_survives_the_mac_sleeping() -> None:
    # Last pass 6 h ago saw our box; it has since finished and gone.
    state = {"credit": 50.0, "at": NOW - 6 * HOUR, "seen": {"7": [0.5, NOW - 6 * HOUR]}}
    assert "credit" not in keys([], state=state, credit=48)


def test_due_repeats_hourly_but_says_a_once_alert_once() -> None:
    alerts = [monitor.Alert("name:1", "x"), monitor.Alert("new:2", "y", once=True)]
    sent = {"name:1": NOW - 60, "new:2": NOW - 2 * HOUR}
    assert monitor.due(alerts, sent, NOW) == []
    assert monitor.due(alerts, sent, NOW + HOUR) == alerts[:1]


@pytest.fixture
def account(tmp_path: Path, api: Api, monkeypatch: pytest.MonkeyPatch) -> Api:
    monkeypatch.setenv("FFM_HOME", str(tmp_path / "ffm"))
    monkeypatch.setenv("FFM_VAST_URL", api.url)
    monkeypatch.setenv("FFM_NTFY_URL", api.url)
    (tmp_path / "ffm").mkdir()
    (tmp_path / "ffm/monitor_key").write_text("secret-key\n")
    return api


def listing(*instances: dict[str, Any], next_token: str | None = None) -> tuple[int, dict[str, Any]]:
    return 200, {"instances": list(instances), "next_token": next_token}


CREDIT = (200, {"credit": 50.0})
OK: tuple[int, dict[str, Any]] = (200, {})


def posts(api: Api) -> list[str]:
    return [r[3].decode() for r in api.requests if r[0] == "POST"]


def test_run_alerts_once_per_hour_with_only_an_id_and_reason(
    account: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(monitor, "notify", lambda text, urgent=True: sent.append(text) or True)
    for at in (NOW, NOW + 600, NOW + HOUR):
        account.replies += [listing(box(9, "secret-label")), CREDIT]
        assert monitor.run(at) == 0
    assert sent == ["9: name starts with neither ffm- nor yxl-"] * 2
    assert account.requests[0][2]["authorization"] == "Bearer secret-key"
    assert set(account.methods()) == {"GET"}  # it only ever reads vast.ai


def test_run_follows_pages(account: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(monitor, "notify", lambda text, urgent=True: sent.append(text) or True)
    account.replies += [listing(box(1, "a"), next_token="n"), listing(box(2, "b")), CREDIT]
    monitor.run(NOW)
    assert [s.split(":")[0] for s in sent] == ["1", "2"]
    assert "after_token=n" in account.requests[1][1]


@pytest.mark.parametrize("reply", [(401, {"msg": "needs 2FA"}), (200, {"error": True})])
def test_run_reports_blindness_on_the_third_failure(
    account: Api, monkeypatch: pytest.MonkeyPatch, reply: tuple[int, dict[str, Any]]
) -> None:
    sent: list[str] = []
    monkeypatch.setattr(monitor, "notify", lambda text, urgent=True: sent.append(text) or True)
    for n in range(4):
        account.replies.append(reply)
        assert monitor.run(NOW + 600 * n) == 1
        assert len(sent) == (1 if n >= 2 else 0)
    assert "cannot read vast.ai" in sent[0]


def test_an_undelivered_credit_alert_is_raised_again(account: Api, monkeypatch: pytest.MonkeyPatch) -> None:
    delivered = [False]
    sent: list[str] = []
    monkeypatch.setattr(monitor, "notify", lambda text, urgent=True: sent.append(text) or delivered[0])
    account.replies += [listing(), CREDIT]
    monitor.run(NOW)
    for at, code in ((NOW + 600, 1), (NOW + 1200, 0)):
        account.replies += [listing(), (200, {"credit": 40.0})]
        assert monitor.run(at) == code
        delivered[0] = True
    assert len(sent) == 2 and "credit" in sent[1]


def test_notify_posts_to_a_private_random_topic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    got: list[tuple[str, bytes]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            got.append((self.path, self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("FFM_HOME", str(tmp_path))
    monkeypatch.setenv("FFM_NTFY_URL", f"http://127.0.0.1:{server.server_port}")
    try:
        assert monitor.notify("hello")
    finally:
        server.shutdown()
    topic = (tmp_path / "ntfy_topic").read_text().strip()
    assert got == [(f"/{topic}", b"hello")]
    assert len(topic) > 20 and (tmp_path / "ntfy_topic").stat().st_mode & 0o077 == 0
    assert not monitor.notify("server gone")


def test_record_round_trip_skips_bad_lines(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FFM_HOME", str(tmp_path))
    assert monitor.recorded() == {}
    monitor.record(5, 3600)
    with (tmp_path / "launched.jsonl").open("a") as f:
        f.write("half a li\n" + json.dumps({"id": 6}) + "\n")
    assert list(monitor.recorded()) == [5]


def test_install_runs_a_copy_every_ten_minutes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, ...]] = []
    monkeypatch.setattr(monitor, "launchctl", lambda *a: calls.append(a) or 0)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("FFM_HOME", raising=False)
    assert monitor.main(["install"]) == 0
    agent = plistlib.loads((tmp_path / "Library/LaunchAgents/com.ffm.monitor.plist").read_bytes())
    script = tmp_path / ".config/ffm/monitor.py"
    assert agent["ProgramArguments"] == ["/usr/bin/python3", str(script), "run"]
    assert agent["StartInterval"] == 600 and script.is_file()
    assert [c[0] for c in calls] == ["bootout", "bootstrap"]
    assert monitor.main(["uninstall"]) == 0
    assert not (tmp_path / "Library/LaunchAgents/com.ffm.monitor.plist").exists()
