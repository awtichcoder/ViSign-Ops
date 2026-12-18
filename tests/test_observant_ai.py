"""Cầu nối ObservantAI (integrations/observant_ai): output gọn, gợi ý khâu gốc do code rút ra, đọc nhật ký cảnh báo,
và 4 tool async chạy được với máy chủ live thật (TestClient qua httpx transport)."""

from __future__ import annotations

import asyncio
import copy
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.config import ROOT
from backend.live.server import create_app
from integrations.observant_ai import visign_tools as vt
from tests.test_live import FakeExtractor, FakePredictor, live_settings, mock_composer

FIXTURE = ROOT / "docs" / "gd5" / "dashboard_fake_camera.json"
NOW = datetime(2026, 12, 18, 6, 0, tzinfo=UTC)


@pytest.fixture()
def snap() -> dict[str, Any]:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def with_alerts(snap: dict[str, Any], *rules: tuple[str, str], **patch: Any) -> dict[str, Any]:
    s = copy.deepcopy(snap)
    s["alerts"]["active"] = [{"rule": r, "severity": sev} for r, sev in rules]
    for key, value in patch.items():
        s[key] = {**s.get(key, {}), **value}
    return s


def test_metrics_summary_is_compact_and_keeps_what_matters(snap: dict[str, Any]) -> None:
    out = vt.metrics_summary(snap)
    text = json.dumps(out, ensure_ascii=False)
    assert len(text) < 1600 < len(json.dumps(snap))          # model 4B chỉ có 4096 token context
    for dropped in ("history", "recent", "rules", "labels", "phoenix", "client"):
        assert f'"{dropped}"' not in text
    assert out["slowest_stage"] == "mediapipe" and out["stages_p50_ms"]["mediapipe"] == 92.2
    assert out["latency_ms"]["frame_e2e_ms"]["p95"] == 212.8 and out["frames"]["drop_rate"] == 0.2614
    assert out["alerts_active"] == ["mediapipe_slow (warning)", "retry_rate (warning)"]
    assert "backend_total" not in out["stages_p50_ms"]       # tổng, không phải một khâu


def test_overview_status_from_alert_severity(snap: dict[str, Any]) -> None:
    ok = {"reachable": True, "status": "ok"}
    assert vt.overview_summary(snap, ok, now=NOW)["services"]["visign"]["status"] == "warn"
    assert vt.overview_summary(with_alerts(snap), ok, now=NOW)["services"]["visign"]["status"] == "ok"
    cost_only = with_alerts(snap, ("daily_tokens", "warning"))
    assert vt.overview_summary(cost_only, ok, now=NOW)["services"]["visign"]["status"] == "ok"   # chi phí, không sự cố
    crit = with_alerts(snap, ("e2e_frame_latency", "critical"))
    assert vt.overview_summary(crit, ok, now=NOW)["services"]["visign"]["status"] == "crit"
    down = vt.overview_summary(None, {"reachable": False}, now=NOW)
    assert down["services"]["visign"] == {"status": "crit", "reachable": False}
    assert down["error_origin_hint"] and down["stage_origin_hint"] is None


@pytest.mark.parametrize(("rules", "patch", "expect", "not_expect"), [
    ([], {}, None, None),
    ([("e2e_frame_latency", "critical")], {}, "MediaPipe", "trình duyệt"),
    ([("e2e_frame_latency", "critical")], {"stages": {"mediapipe": {"p50": 20}, "model": {"p50": 400}}},
     "khâu chậm nhất là model", "MediaPipe"),
    ([("mediapipe_slow", "warning")], {}, "dấu hiệu sớm", None),
    ([("e2e_client_latency", "critical")], {}, "mạng hoặc trình duyệt", "MediaPipe"),
    ([("frame_drop_rate", "warning")], {"stages": {"mediapipe": {"p50": 20}}}, "giảm max_fps", None),
    ([("frame_drop_rate", "warning"), ("mediapipe_slow", "warning")], {}, "không kịp", "max_fps"),
    ([("fallback_streak", "critical")], {}, "json_invalid", "nhận dạng ký hiệu bị"),
    ([("e2e_sentence_latency", "critical")], {"compose": {"errors": {"format": 0, "semantic": 0, "call": 0}}},
     "LLM phản hồi chậm", None),
    ([("e2e_sentence_latency", "critical")], {}, "LLM lỗi", "phản hồi chậm"),
    ([("gloss_repeat", "warning")], {}, "bị kẹt", None),
    ([("daily_tokens", "warning")], {}, "chi phí", None),
])
def test_stage_origin_hint_rules(snap: dict[str, Any], rules: list, patch: dict, expect: str | None,
                                 not_expect: str | None) -> None:
    s = with_alerts(snap, *rules, **patch)
    hint = vt.stage_origin_hint(s)
    if expect is None:
        assert hint is None
        return
    assert hint is not None and expect in hint
    if not_expect:
        assert not_expect not in hint


def write_log(path: Path, entries: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries) + "{hỏng\n", encoding="utf-8")


def alert(minutes_ago: float, rule: str, state: str, severity: str, **extra: Any) -> dict[str, Any]:
    ts = (NOW - timedelta(minutes=minutes_ago)).isoformat(timespec="milliseconds")
    return {"ts": ts, "rule": rule, "state": state, "severity": severity, "kind": "latency", "value": 92.46,
            "threshold": 60, "detail": "p50 92 ms", "message": "dài", "llm.model": "mock", **extra}


def test_alert_log_summary_shape_and_filters(tmp_path: Path) -> None:
    log = tmp_path / "alerts.jsonl"
    write_log(log, [alert(50, "e2e_frame_latency", "firing", "critical"),
                    alert(45, "e2e_frame_latency", "resolved", "critical", duration_s=300.0),
                    alert(5, "mediapipe_slow", "firing", "warning"),
                    alert(2, "fallback_streak", "firing", "critical")])
    entries = vt.read_alert_log(log, None, NOW)
    assert entries is not None and len(entries) == 4                       # dòng hỏng bị bỏ
    out = vt.alert_log_summary(entries, lines=10, now=NOW)
    assert set(out) == {"service", "available", "now_utc", "window", "note", "summary", "filter_level", "returned",
                        "lines"}
    assert out["summary"]["still_firing"] == ["fallback_streak", "mediapipe_slow"]
    assert out["summary"]["level_counts"] == {"error": 2, "info": 1, "warning": 1}
    assert out["lines"][1] == "05:15:00 info resolved e2e_frame_latency value=92.46 threshold=60 duration_s=300.0 " \
                              "detail=p50 92 ms"
    assert "llm.model" not in json.dumps(out) and "dài" not in json.dumps(out, ensure_ascii=False)
    errors = vt.alert_log_summary(entries, level="error", lines=1, now=NOW)
    assert errors["returned"] == 1 and "fallback_streak" in errors["lines"][0]
    recent = vt.read_alert_log(log, 10, NOW)
    assert recent is not None and [e["rule"] for e in recent] == ["mediapipe_slow", "fallback_streak"]
    assert vt.alert_log_summary(entries * 20, lines=999, now=NOW)["returned"] == vt.MAX_LOG_LINES
    assert vt.read_alert_log(tmp_path / "khong-co.jsonl", None, NOW) is None


def test_tools_against_live_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bốn tool async gọi máy chủ live thật (không mở cổng): /health và /api/monitor đúng hợp đồng."""
    s = live_settings(tmp_path)
    app = create_app(s, predictor=FakePredictor(), composer=mock_composer(s, tmp_path),  # type: ignore[arg-type]
                     extractor_factory=FakeExtractor)
    transport = httpx.ASGITransport(app=app)
    real = httpx.AsyncClient

    def client(**kw: Any) -> httpx.AsyncClient:
        return real(transport=transport, **kw)

    monkeypatch.setattr(vt.httpx, "AsyncClient", client)
    base = "http://127.0.0.1:8100"

    health = asyncio.run(vt.check_health(base))
    assert health["reachable"] and health["status"] == "ok" and health["checks"]["llm"] == "mock"
    metrics = asyncio.run(vt.get_metrics(base, minutes=5))
    assert metrics["reachable"] and metrics["window"] == "300 giây gần nhất" and metrics["alerts_active"] == []
    overview = asyncio.run(vt.get_overview(base))
    assert overview["services"]["visign"]["status"] == "ok" and overview["stage_origin_hint"] is None
    logs = asyncio.run(vt.get_recent_logs(tmp_path / "logs" / "alerts.jsonl"))
    assert logs["available"] is False                                    # chưa có cảnh báo nào được ghi

    evil = asyncio.run(vt.check_health("http://evil.example"))           # máy chủ vẫn chặn Host lạ
    assert evil["status_code"] == 400


def test_tool_reports_unreachable_instead_of_raising(monkeypatch: pytest.MonkeyPatch) -> None:
    """ViSign tắt không phải lỗi của agent: tool trả reachable False để LLM báo lại."""
    real = httpx.AsyncClient

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("từ chối", request=request)

    monkeypatch.setattr(vt.httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    base = "http://127.0.0.1:8100"
    assert asyncio.run(vt.check_health(base)) == {"service": "visign", "reachable": False, "error": "ConnectError"}
    assert asyncio.run(vt.get_metrics(base))["reachable"] is False
    assert asyncio.run(vt.get_overview(base))["services"]["visign"]["status"] == "crit"
