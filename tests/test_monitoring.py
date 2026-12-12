"""GĐ5: trace (cây span, thuộc tính chung, KHÔNG có frame/keypoint/khóa), số liệu dashboard, từng quy tắc cảnh báo."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend.compose import SentenceComposer, TranslationCache
from backend.config import ROOT, Settings
from backend.live.server import HEADER, create_app
from backend.llm.client import LLMClient, LLMError, LLMResult
from backend.llm.mock import MockBackend
from backend.observability.alerts import AlertEngine
from backend.observability.baselines import parity, webcam
from backend.observability.config import MonitoringConfig, Price, PricingConfig, load_monitoring_config, resolve_price
from backend.observability.monitor import Monitor
from backend.observability.tracing import FrameTimeline, Telemetry, sanitize
from backend.validation_log import ValidationLogger
from tests.test_live import FakeExtractor, FakePredictor, jpeg, live_settings

CONFIG = ROOT / "backend" / "resources" / "monitoring.toml"
# khóa giả, ghép lúc chạy để lệnh quét khóa trên lịch sử git không báo nhầm
SECRET = "sk-" + "TESTSECRET" + "abcdefghijklmnopqrstuvwxyz0123"
HEADER_SECRET = "hdr-secret-value-987654321"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make_monitor(tmp_path: Path, clock: Clock, **rule_overrides: dict[str, Any]) -> Monitor:
    raw = load_monitoring_config(CONFIG).model_dump()
    for r in raw["alerts"]:
        r.update(rule_overrides.get(r["id"], {}))
    cfg = MonitoringConfig.model_validate(raw)
    return Monitor(cfg, alert_log=tmp_path / "alerts.jsonl", state_path=tmp_path / "daily.json", clock=clock)


def tl(total_ms: float = 50.0, mp_ms: float = 20.0, valid: bool = True, t0: float = 100.0) -> FrameTimeline:
    mp_start = t0 + 0.002
    return FrameTimeline(ts_ms=0, recv=t0, take=t0 + 0.001, decoded=mp_start, mp_done=mp_start + mp_ms / 1000,
                         validate=(mp_start + mp_ms / 1000, mp_start + mp_ms / 1000 + 0.0005), valid=valid,
                         enq=t0 + total_ms / 1000 - 0.0002, send=(t0 + total_ms / 1000 - 0.0001, t0 + total_ms / 1000))


def composer(tmp_path: Path, faults: list[str], max_retries: int = 3, telemetry: Telemetry | None = None,
             settings: Settings | None = None) -> SentenceComposer:
    s = settings or Settings(_env_file=None, mock_llm=True, compose_log_path=tmp_path / "c.jsonl")  # type: ignore[call-arg]
    return SentenceComposer(LLMClient(MockBackend(faults=faults), s), s, cache=TranslationCache(0),
                            logger=ValidationLogger(tmp_path / "c.jsonl", "compose"), max_retries=max_retries,
                            telemetry=telemetry)


GLOSSES = [("bạn", 0.9), ("hiểu", 0.85)]


def fired(m: Monitor, rule: str) -> bool:
    return rule in m.engine.active


def log_lines(tmp_path: Path) -> list[dict[str, Any]]:
    p = tmp_path / "alerts.jsonl"
    return [json.loads(x) for x in p.read_text("utf-8").splitlines()] if p.exists() else []


# ---- cấu hình --------------------------------------------------------------------------------------

def test_shipped_config_has_every_requested_rule() -> None:
    cfg = load_monitoring_config(CONFIG)
    kinds = {r.id: r.kind for r in cfg.alerts}
    assert kinds == {
        "e2e_frame_latency": "latency", "e2e_client_latency": "latency", "e2e_sentence_latency": "latency",
        "mediapipe_slow": "latency", "frame_drop_rate": "ratio", "validation_error_repeat": "consecutive_error",
        "retry_rate": "window_mean", "fallback_streak": "streak", "gloss_repeat": "gloss_repeat",
        "daily_tokens": "daily_tokens"}
    assert cfg.rule("e2e_frame_latency").threshold == 1500 and cfg.rule("mediapipe_slow").threshold == 60  # type: ignore[union-attr]
    assert cfg.rule("frame_drop_rate").threshold == 0.30 and cfg.rule("retry_rate").window_s == 300  # type: ignore[union-attr]


def test_config_rejects_unknown_fields_and_duplicate_ids() -> None:
    base = {"id": "x", "kind": "streak", "event": "fallback", "n": 3}
    with pytest.raises(ValueError):
        MonitoringConfig.model_validate({"alerts": [{**base, "treshold": 3}]})
    with pytest.raises(ValueError, match="trùng"):
        MonitoringConfig.model_validate({"alerts": [base, base]})


def test_otel_endpoint_must_be_loopback() -> None:
    with pytest.raises(ValueError, match="OTEL_ENDPOINT"):
        Settings(_env_file=None, otel_endpoint="https://collector.example.com/v1/traces")  # type: ignore[call-arg]
    assert Settings(_env_file=None).otel_endpoint.startswith("http://127.0.0.1")  # type: ignore[call-arg]


def test_price_table_env_overrides_and_unknown(tmp_path: Path) -> None:
    table = PricingConfig(models={"m1": Price(input_per_1m=1.0, output_per_1m=2.0)})
    assert resolve_price(table, "m1") == (Price(input_per_1m=1.0, output_per_1m=2.0), "table")
    assert resolve_price(table, "m1", 5.0, 0.0)[1] == "env"
    assert resolve_price(table, "m2") == (Price(input_per_1m=0, output_per_1m=0), "unknown")
    cfg = tmp_path / "mon.toml"
    cfg.write_text('[pricing.models.mock]\ninput_per_1m = 1000000.0\noutput_per_1m = 2000000.0\n', encoding="utf-8")
    s = Settings(_env_file=None, mock_llm=True, monitoring_config_path=cfg)  # type: ignore[call-arg]
    res = LLMClient(MockBackend(), s).complete([{"role": "user", "content": "bạn:0.9|hiểu:0.9"}])
    assert res.cost_usd == pytest.approx(res.input_tokens * 1.0 + res.output_tokens * 2.0)


# ---- từng quy tắc cảnh báo ---------------------------------------------------------------------------

def test_rule_e2e_frame_latency(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for _ in range(2):
        m.frame_done(tl(total_ms=2000))
        clk.t += 1
    m.tick()
    assert not fired(m, "e2e_frame_latency")               # chưa đủ 3 mẫu
    m.frame_done(tl(total_ms=2000))
    m.tick()
    assert fired(m, "e2e_frame_latency")
    clk.t += 11                                            # hết cửa sổ 10 s, frame nhanh trở lại
    for _ in range(5):
        m.frame_done(tl(total_ms=40))
    m.tick()
    assert fired(m, "e2e_frame_latency")                   # resolve_after_s = 10: chưa tắt ngay
    clk.t += 10
    m.frame_done(tl(total_ms=40))
    m.tick()
    assert not fired(m, "e2e_frame_latency")
    states = [r["state"] for r in log_lines(tmp_path) if r["rule"] == "e2e_frame_latency"]
    assert states == ["firing", "resolved"]


def test_rule_e2e_client_latency(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for v in (2000, 2100):
        m.client_stats({"e2e_ms_p95": v})
    m.tick()
    assert not fired(m, "e2e_client_latency")
    m.client_stats({"e2e_ms_p95": 1900, "e2e_ms_p50": 300})
    m.tick()
    assert fired(m, "e2e_client_latency")


def test_rule_e2e_sentence_latency(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    c = composer(tmp_path, [])
    m.sentence(c.compose(GLOSSES), e2e_ms=1400)
    assert not fired(m, "e2e_sentence_latency")
    m.sentence(c.compose(GLOSSES), e2e_ms=1600)
    assert fired(m, "e2e_sentence_latency")
    clk.t += 61
    m.tick()
    assert not fired(m, "e2e_sentence_latency")


def test_rule_mediapipe_slow(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for _ in range(9):
        m.frame_done(tl(mp_ms=70))
    m.tick()
    assert not fired(m, "mediapipe_slow")                  # cần 10 mẫu
    m.frame_done(tl(mp_ms=70))
    m.tick()
    assert fired(m, "mediapipe_slow")
    rec = next(r for r in log_lines(tmp_path) if r["rule"] == "mediapipe_slow")
    assert rec["value"] == pytest.approx(70, abs=0.5) and rec["threshold"] == 60 and rec["severity"] == "warning"


def test_rule_frame_drop_rate(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for i in range(30):
        m.frame_received(dropped_previous=i < 9)          # 9/30 = 30%: chưa vượt
    m.tick()
    assert not fired(m, "frame_drop_rate")
    m.frame_received(dropped_previous=True)               # 10/31 = 32%
    m.tick()
    assert fired(m, "frame_drop_rate")


def test_rule_validation_error_repeat(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    m.sentence(composer(tmp_path, ["bad_json"], max_retries=1).compose(GLOSSES), e2e_ms=5)   # 2 lần thử lỗi
    assert not fired(m, "validation_error_repeat")
    m.sentence(composer(tmp_path, ["bad_json", "ok"]).compose(GLOSSES), e2e_ms=5)            # lỗi rồi đúng: reset
    assert not fired(m, "validation_error_repeat")
    m.sentence(composer(tmp_path, ["bad_json"], max_retries=2).compose(GLOSSES), e2e_ms=5)   # 3 lỗi liên tiếp
    assert fired(m, "validation_error_repeat")
    assert "json_invalid" in m.engine.active["validation_error_repeat"]["detail"]
    m.sentence(composer(tmp_path, []).compose(GLOSSES), e2e_ms=5)
    assert not fired(m, "validation_error_repeat")


def test_rule_validation_error_repeat_needs_same_error(tmp_path: Path) -> None:
    m = make_monitor(tmp_path, Clock())
    m.sentence(composer(tmp_path, ["bad_json", "missing_field", "bad_json", "missing_field"]).compose(GLOSSES), 5)
    assert not fired(m, "validation_error_repeat")       # 4 lỗi nhưng không cùng loại 3 lần liền


def test_rule_retry_rate(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    c = composer(tmp_path, ["bad_json", "ok"])             # mỗi câu 1 retry
    for _ in range(2):
        m.sentence(c.compose(GLOSSES), e2e_ms=5)
        clk.t += 10
    assert not fired(m, "retry_rate")                      # cần 3 câu
    m.sentence(c.compose(GLOSSES), e2e_ms=5)
    assert fired(m, "retry_rate")
    clk.t += 301
    m.tick()
    assert not fired(m, "retry_rate")


def test_rule_fallback_streak(tmp_path: Path) -> None:
    m = make_monitor(tmp_path, Clock())
    bad = composer(tmp_path, ["api_error"])
    for i in range(3):
        res = bad.compose(GLOSSES)
        assert res.source == "fallback"
        assert fired(m, "fallback_streak") is False
        m.sentence(res, e2e_ms=5)
    assert fired(m, "fallback_streak")
    m.sentence(composer(tmp_path, []).compose(GLOSSES), e2e_ms=5)
    assert not fired(m, "fallback_streak")


def test_rule_gloss_repeat(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for _ in range(4):
        m.gloss("bạn")
        clk.t += 1
    m.gloss("hiểu")
    assert not fired(m, "gloss_repeat")                    # 4 lần: chưa vượt
    m.gloss("bạn")
    assert fired(m, "gloss_repeat") and "bạn" in m.engine.active["gloss_repeat"]["detail"]
    clk.t += 11
    m.tick()
    assert not fired(m, "gloss_repeat")


def test_rule_daily_tokens_persists_and_resets_next_day(tmp_path: Path) -> None:
    day = {"d": "2026-12-10"}
    clk = Clock()

    def mk() -> Monitor:
        raw = load_monitoring_config(CONFIG).model_dump()
        for r in raw["alerts"]:
            if r["id"] == "daily_tokens":
                r["threshold"] = 500
        return Monitor(MonitoringConfig.model_validate(raw), alert_log=tmp_path / "alerts.jsonl",
                       state_path=tmp_path / "daily.json", clock=clk, today=lambda: day["d"])

    c = composer(tmp_path, [])
    m = mk()
    m.sentence(c.compose(GLOSSES), e2e_ms=5)               # ~240 token
    assert not fired(m, "daily_tokens")
    m2 = mk()                                              # khởi động lại: vẫn nhớ token hôm nay
    assert m2.daily.today_tokens() == m.daily.today_tokens()
    m2.sentence(c.compose(GLOSSES), e2e_ms=5)
    m2.sentence(c.compose(GLOSSES), e2e_ms=5)
    assert fired(m2, "daily_tokens")
    day["d"] = "2026-12-11"
    m2.tick()
    assert not fired(m2, "daily_tokens")


def test_alert_listeners_and_engine_snapshot(tmp_path: Path) -> None:
    m = make_monitor(tmp_path, Clock())
    got: list[dict[str, Any]] = []
    m.listeners.append(got.append)
    m.listeners.append(lambda rec: 1 / 0)                  # người nghe hỏng không làm hỏng Monitor
    for _ in range(5):
        m.gloss("bạn")
    assert [g["rule"] for g in got] == ["gloss_repeat"]
    snap = m.engine.snapshot()
    assert snap["active"][0]["rule"] == "gloss_repeat" and snap["thresholds"]["daily_tokens"] == 200000


def test_engine_only_logs_transitions(tmp_path: Path) -> None:
    m = make_monitor(tmp_path, Clock())
    for _ in range(12):
        m.frame_done(tl(mp_ms=80))
        m.tick()
    assert [r["state"] for r in log_lines(tmp_path) if r["rule"] == "mediapipe_slow"] == ["firing"]
    assert isinstance(m.engine, AlertEngine) and m.engine.fired["mediapipe_slow"] == 1


# ---- số liệu dashboard -------------------------------------------------------------------------------

def test_snapshot_compose_and_token_metrics(tmp_path: Path) -> None:
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    s = Settings(_env_file=None, mock_llm=True, compose_log_path=tmp_path / "c.jsonl")  # type: ignore[call-arg]
    ok = SentenceComposer(LLMClient(MockBackend(), s), s, cache=TranslationCache(8),
                          logger=ValidationLogger(tmp_path / "c.jsonl", "compose"))
    m.sentence(ok.compose(GLOSSES), 5)                     # llm, lần đầu đúng
    m.sentence(ok.compose(GLOSSES), 5)                     # cache
    m.sentence(ok.compose([("bạn", 0.9)]), 5)              # single
    m.sentence(composer(tmp_path, ["wrong_gloss", "ok"]).compose(GLOSSES), 5)   # 1 retry, lỗi format
    m.sentence(composer(tmp_path, ["reinterpret", "ok"]).compose(GLOSSES), 5)   # 1 retry, lỗi semantic
    m.sentence(composer(tmp_path, ["api_error"]).compose(GLOSSES), 5)           # fallback, lỗi gọi
    for i in range(20):
        m.frame_received(dropped_previous=i % 4 == 0)
        m.frame_done(tl())
    c = m.snapshot(60)["compose"]
    assert c["sentences"] == 6 and c["llm_sentences"] == 4
    assert c["first_pass_rate"] == pytest.approx(1 / 3, abs=1e-3)    # 3 câu có lần thử LLM hoàn tất, 1 đúng ngay
    assert c["errors"] == {"format": 1, "semantic": 1, "call": 1}
    assert c["fallback_rate"] == pytest.approx(1 / 6, abs=1e-3) and c["cache_hit_rate"] == pytest.approx(1 / 5, abs=1e-3)
    assert c["retries_per_sentence"] == pytest.approx(0.5)
    snap = m.snapshot(60)
    assert snap["frames"]["drop_rate"] == pytest.approx(0.25)
    assert snap["tokens"]["input"] > 0 and snap["tokens"]["per_sentence"]["input"] > 0
    assert snap["latency"]["frame_e2e_ms"]["p95"] == pytest.approx(50, abs=0.5)
    assert snap["stages"]["mediapipe"]["p50"] == pytest.approx(20, abs=0.5)


def test_baselines_parse_reports(tmp_path: Path) -> None:
    rows = parity()
    assert any(r["impl"].startswith("python") and r["mediapipe_ms_p50"] > 0 for r in rows)
    report = tmp_path / "webcam_report.md"
    report.write_text(
        "## Phiên `abc12345` (2026-12-07T07:56:11.913+00:00 → x, 101 s)\n\n"
        "- mô hình `m`, cấu hình frame `1280x720_q70@15`, frame thật 1280×720\n"
        "- FPS (trung vị các mục 10 s): camera 29.8, trình duyệt gửi 13.2, backend xử lý 8.8\n"
        "- frame: nhận 1259, xử lý 844, bỏ ở backend 415 (33%), bỏ ở trình duyệt 40, lỗi giải mã 0\n\n"
        "| bước | p50 ms | p95 ms |\n|---|---|---|\n| MediaPipe Holistic | 88.52 | 122.1 |\n"
        "| backend nhận frame -> gửi xong tin keypoints | 144.65 | 201.6 |\n", encoding="utf-8")
    w = webcam(report)
    assert w is not None and w["session"] == "abc12345" and w["fps_processed"] == 8.8
    assert w["drop_rate"] == pytest.approx(415 / 1259, abs=1e-3)
    assert w["stages_ms"]["mediapipe"] == {"p50": 88.52, "p95": 122.1} and "backend_total" in w["stages_ms"]
    assert webcam(tmp_path / "missing.md") is None


# ---- tracing: an toàn dữ liệu -------------------------------------------------------------------------

def test_sanitize_drops_frames_keypoints_and_secrets() -> None:
    frame = jpeg(1)
    kp = np.random.default_rng(0).random((21, 3)).astype(np.float32)
    out = sanitize({
        "frame.width": 1280, "keypoint.rejected": 3, "ok.list": [1.0, 2.0], "gloss.emitted": "bạn",
        "frame": frame, "frame.bytes": frame, "image": "x", "jpeg.b64": base64.b64encode(frame).decode(),
        "left_hand": kp, "keypoints": kp.tolist(), "pose.flat": kp.reshape(-1).tolist(), "nested": {"a": 1},
        "headers": {"Authorization": "Bearer abc"}, "api_key": SECRET, "msg": f"lỗi khóa {SECRET} và {HEADER_SECRET}",
        "nan": float("nan"), "np.scalar": np.float32(1.5),
    }, secrets=[HEADER_SECRET])
    assert set(out) == {"frame.width", "keypoint.rejected", "ok.list", "gloss.emitted", "msg", "np.scalar"}
    assert SECRET not in out["msg"] and HEADER_SECRET not in out["msg"] and out["np.scalar"] == 1.5


def _all_span_text(spans: list[Any]) -> str:
    parts = []
    for sp in spans:
        parts.append(sp.name)
        parts.append(json.dumps(dict(sp.attributes or {}), ensure_ascii=False, default=str))
        parts.append(str(sp.status.description or ""))
        parts.extend(json.dumps(dict(e.attributes or {}), default=str) for e in sp.events)
        parts.append(json.dumps(dict(sp.resource.attributes), default=str))
    return "\n".join(parts)


class LeakyBackend(MockBackend):
    """Lỗi gọi API có thông báo chứa khóa (giả lập endpoint trả lỗi kèm khóa)."""

    def complete(self, messages, *, max_tokens, temperature, json_mode) -> LLMResult:  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.calls == 1:
            raise LLMError("http", f"khóa {SECRET} không hợp lệ, header {HEADER_SECRET}", 401)
        return super().complete(messages, max_tokens=max_tokens, temperature=temperature, json_mode=json_mode)


def run_live(tmp_path: Path, backend: MockBackend, frames: int = 40, sample_s: float = 1e-9
             ) -> tuple[list[Any], dict[str, Any], list[bytes]]:
    s = live_settings(tmp_path).model_copy(update={
        "openai_api_key": __import__("pydantic").SecretStr(SECRET),
        "llm_extra_headers": {"X-Actor": __import__("pydantic").SecretStr(HEADER_SECRET)}})
    exp = InMemorySpanExporter()
    tel = Telemetry(settings=s, exporters=[exp], sample_s=sample_s)
    comp = SentenceComposer(LLMClient(backend, s), s, cache=TranslationCache(8),
                            logger=ValidationLogger(tmp_path / "logs" / "compose.jsonl", "compose"))
    mon = make_monitor(tmp_path, Clock())
    mon.clock = time.monotonic
    app = create_app(s, predictor=FakePredictor(), composer=comp, extractor_factory=FakeExtractor,  # type: ignore[arg-type]
                     extra_hosts=("testserver",), telemetry=tel, monitor=mon)
    client = TestClient(app)
    sent = [jpeg(i) for i in range(3)]
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        for i in range(frames):
            ws.send_bytes(HEADER.pack(float(i * 100)) + sent[i % 3])
            time.sleep(0.004)
        ws.send_text(json.dumps({"type": "client_stats", "fps_camera": 30, "e2e_ms_p50": 80, "e2e_ms_p95": 140}))
        for _ in range(500):
            m = ws.receive_json()
            if m["type"] == "gloss" and m["gloss"] == "hiểu":
                ws.send_text(json.dumps({"type": "end_sentence"}))
            if m["type"] == "sentence":
                assert "_sid" not in m and "_tl" not in m
                break
        time.sleep(0.2)
    snap = client.get("/api/monitor").json()
    tel.flush()
    return list(exp.get_finished_spans()), snap, sent


def test_trace_never_contains_frames_keypoints_or_keys(tmp_path: Path) -> None:
    spans, _, sent = run_live(tmp_path, LeakyBackend(faults=["bad_json", "ok"]))
    text = _all_span_text(spans)
    assert SECRET not in text and HEADER_SECRET not in text and "sk-TEST" not in text
    for f in sent:
        assert base64.b64encode(f[:48]).decode()[:40] not in text
    assert "/9j/" not in text and "\\xff\\xd8" not in text
    for sp in spans:
        for k, v in (sp.attributes or {}).items():
            assert not isinstance(v, (bytes, bytearray))
            leaf = k.rsplit(".", 1)[-1]
            assert leaf not in {"pose", "left_hand", "right_hand", "face", "keypoints", "landmarks", "frame", "image",
                                "api_key", "authorization", "headers"}, k
            if isinstance(v, (list, tuple)) and v and not isinstance(v[0], str):
                assert len(v) <= 32, k                      # không có mảng keypoint


def test_trace_tree_and_common_attributes(tmp_path: Path) -> None:
    spans, snap, _ = run_live(tmp_path, MockBackend(faults=["api_error", "bad_json", "ok"]))
    names = [sp.name for sp in spans]
    for n in ("frame", "frame.receive", "frame.decode_jpeg", "mediapipe", "keypoint.validate", "keypoint.normalize",
              "recognize.model", "ws.send", "sentence", "sentence.buffer", "compose", "llm.attempt"):
        assert n in names, n
    by_id = {sp.context.span_id: sp for sp in spans}
    sentence = next(sp for sp in spans if sp.name == "sentence")
    kids = sorted(sp.name for sp in spans if sp.parent is not None and sp.parent.span_id == sentence.context.span_id)
    assert kids == ["compose", "sentence.buffer", "ws.send"]
    compose = next(sp for sp in spans if sp.name == "compose")
    attempts = [sp for sp in spans if sp.parent is not None and sp.parent.span_id == compose.context.span_id]
    # câu đầu: lần 1 lỗi gọi API -> fallback ngay (không retry lỗi mạng)
    assert [a.name for a in attempts] == ["llm.attempt", "compose.fallback"]
    assert attempts[0].attributes["llm.outcome"] == "call" and attempts[0].status.status_code.name == "ERROR"
    frame = next(sp for sp in spans if sp.name == "frame" and sp.parent is None)
    assert sum(1 for sp in spans if sp.parent is not None and sp.parent.span_id == frame.context.span_id) >= 5
    for sp in spans:                                       # thuộc tính chung trên MỌI span
        a = sp.attributes or {}
        assert a["visign.version"] == "fake-v1+prompt-v1+schema-v1" and a["visign.version.schema"] == "v1"
        assert a["llm.backend"] == "mock" and a["validation.level"] == "format+semantic"
        assert a["frame.config.jpeg_quality"] == 90 and a["frame.config.width"] == 1280
    assert all(sp.parent is None or sp.parent.span_id in by_id for sp in spans)
    # dashboard nhận số liệu từ cùng phiên
    assert snap["frames"]["received"] == 40 and snap["latency"]["frame_e2e_ms"]["n"] > 0
    assert snap["compose"]["sentences"] == 1 and snap["compose"]["errors"]["call"] == 1
    assert snap["latency"]["client_e2e_ms"]["p95"] == 140 and snap["labels"]["llm.backend"] == "mock"
    assert snap["phoenix"]["enabled"] is False


def test_llm_attempt_spans_carry_tokens_and_errors(tmp_path: Path) -> None:
    exp = InMemorySpanExporter()
    tel = Telemetry(settings=Settings(_env_file=None), exporters=[exp])  # type: ignore[call-arg]
    res = composer(tmp_path, ["bad_json", "reinterpret", "ok"], telemetry=tel).compose(GLOSSES)
    assert res.source == "llm" and res.attempts == 3
    att = [sp for sp in exp.get_finished_spans() if sp.name == "llm.attempt"]
    assert [sp.attributes["llm.attempt"] for sp in att] == [1, 2, 3]
    assert [sp.attributes["llm.outcome"] for sp in att] == ["format", "semantic", "ok"]
    assert att[0].attributes["openinference.span.kind"] == "LLM"
    assert all(sp.attributes["llm.token_count.prompt"] > 0 for sp in att)
    assert att[0].attributes["input.value"] == "bạn:0.90|hiểu:0.85"
    comp = next(sp for sp in exp.get_finished_spans() if sp.name == "compose")
    assert comp.attributes["compose.attempts"] == 3 and comp.attributes["compose.errors.semantic"] == 1


def test_capture_text_off_removes_gloss_and_llm_text(tmp_path: Path) -> None:
    exp = InMemorySpanExporter()
    tel = Telemetry(settings=Settings(_env_file=None), exporters=[exp], capture_text=False)  # type: ignore[call-arg]
    composer(tmp_path, [], telemetry=tel).compose(GLOSSES)
    text = _all_span_text(list(exp.get_finished_spans()))
    assert "bạn" not in text and "hiểu" not in text


def test_tracing_disabled_is_noop(tmp_path: Path) -> None:
    tel = Telemetry(enabled=False)
    res = composer(tmp_path, ["bad_json", "ok"], telemetry=tel).compose(GLOSSES)
    assert res.source == "llm" and not tel.frame_sampler().take(tl())
    with tel.span("x") as sp:
        sp.set({"a": 1})


def test_phoenix_launcher_is_local_and_telemetry_off() -> None:
    from tools.phoenix_local import phoenix_env

    env = phoenix_env("http://127.0.0.1:6006/v1/traces",
                      base={"PHOENIX_HOST": "0.0.0.0", "PHOENIX_TELEMETRY_ENABLED": "true",
                            "PHOENIX_SQL_DATABASE_URL": "postgresql://remote/db"})
    assert env["PHOENIX_HOST"] == "127.0.0.1" and env["PHOENIX_PORT"] == "6006"
    assert env["PHOENIX_TELEMETRY_ENABLED"] == "false" and env["PHOENIX_ALLOW_EXTERNAL_RESOURCES"] == "false"
    assert "PHOENIX_SQL_DATABASE_URL" not in env and env["PHOENIX_WORKING_DIR"].endswith("phoenix")
    with pytest.raises(SystemExit):
        phoenix_env("http://10.0.0.5:6006/v1/traces", base={})


def test_alert_does_not_flap_when_samples_dip_below_minimum(tmp_path: Path) -> None:
    """FPS thấp: số mẫu trong cửa sổ dao động 9-10 quanh min_samples=10. Cảnh báo đang bật không được tắt chỉ vì
    thiếu mẫu (lỗi thấy ở ảnh chụp dashboard đầu tiên); chỉ tắt khi số liệu hết vượt ngưỡng hoặc cửa sổ trống."""
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for _ in range(10):
        m.frame_done(tl(mp_ms=100))
        clk.t += 1.0                                       # 1 FPS: 10 mẫu trong 10 s
    clk.t -= 1.0
    m.tick()
    assert fired(m, "mediapipe_slow")
    for _ in range(6):                                     # mẫu cũ trượt ra khỏi cửa sổ: còn 9 mẫu, vẫn chậm
        clk.t += 1.1
        m.frame_done(tl(mp_ms=100))
        m.tick()
        assert fired(m, "mediapipe_slow")
    for _ in range(20):                                    # máy nhanh lại (ổn định > 10 s): tắt
        clk.t += 1.0
        m.frame_done(tl(mp_ms=20))
        m.tick()
    assert not fired(m, "mediapipe_slow")
    states = [r["state"] for r in log_lines(tmp_path) if r["rule"] == "mediapipe_slow"]
    assert states == ["firing", "resolved"]
    clk.t += 30                                            # cửa sổ trống (hết frame): không bật lại
    m.tick()
    assert not fired(m, "mediapipe_slow")


def test_insufficient_samples_never_fire(tmp_path: Path) -> None:
    m = make_monitor(tmp_path, Clock())
    for _ in range(9):
        m.frame_done(tl(mp_ms=500))
    m.tick()
    assert not fired(m, "mediapipe_slow")


def test_alert_does_not_flap_when_value_oscillates_around_threshold(tmp_path: Path) -> None:
    """p50 dao động 54 <-> 70 ms quanh ngưỡng 60 (thấy ở ảnh chụp dashboard thứ hai): chỉ bật MỘT lần."""
    clk = Clock()
    m = make_monitor(tmp_path, clk)
    for i in range(60):
        slow = (i // 4) % 2 == 0                           # 4 s chậm, 4 s nhanh, lặp lại
        for _ in range(10):
            m.frame_done(tl(mp_ms=90 if slow else 30))
        m.tick()
        clk.t += 1.0
    assert m.engine.fired["mediapipe_slow"] == 1
    assert [r["state"] for r in log_lines(tmp_path) if r["rule"] == "mediapipe_slow"] == ["firing"]


# ---- GĐ5 bổ sung: span LLM 100%, chỉ span frame lấy mẫu 1/giây -------------------------------------------------
def test_every_llm_attempt_retry_and_fallback_is_traced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Không lấy mẫu span LLM: kể cả khi môi trường đặt OTEL_TRACES_SAMPLER=always_off, mọi lần thử/fallback có span."""
    monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
    exp = InMemorySpanExporter()
    tel = Telemetry(settings=Settings(_env_file=None), exporters=[exp], sample_s=1.0)  # type: ignore[call-arg]
    faults = ["bad_json", "ok", "api_error", "reinterpret", "missing_field", "ok", "bad_json", "bad_json",
              "bad_json", "bad_json", "ok"]
    c = composer(tmp_path, faults, telemetry=tel)
    results = []
    for i in range(60):
        with tel.use(tel.start_root("sentence", attrs={"session.id": f"s{i % 3}"})):
            results.append(c.compose(GLOSSES))
    spans = list(exp.get_finished_spans())
    attempts = sum(len(r.calls) + sum(1 for _, typ, _, _ in r.errors if typ.startswith("llm_")) for r in results)
    retries = sum(r.retries for r in results)
    fallbacks = sum(r.source == "fallback" for r in results)
    assert attempts > 60 and retries > 0 and fallbacks > 0          # kịch bản có đủ retry và fallback
    assert sum(sp.name == "llm.attempt" for sp in spans) == attempts
    assert sum(sp.name == "llm.attempt" and sp.attributes["llm.attempt"] > 1 for sp in spans) == retries
    assert sum(sp.name == "compose.fallback" for sp in spans) == fallbacks
    assert sum(sp.name == "compose" for sp in spans) == 60


def test_only_frame_spans_are_sampled_once_per_second_per_session() -> None:
    tel = Telemetry(settings=Settings(_env_file=None), exporters=[InMemorySpanExporter()], sample_s=1.0)  # type: ignore[call-arg]
    a, b = tel.frame_sampler(), tel.frame_sampler()            # hai phiên: lấy mẫu độc lập

    def frame(t: float, total_ms: float = 40.0) -> FrameTimeline:
        return tl(total_ms=total_ms, t0=t)

    times = [i / 15 for i in range(15 * 5)]                    # 15 FPS trong 5 s
    assert sum(a.take(frame(t)) for t in times) == 5           # 1 frame / giây
    assert sum(b.take(frame(t)) for t in times) == 5
    assert a.take(frame(5.01, total_ms=1600))                  # frame chậm hơn 1,5 s luôn được trace
    assert not Telemetry(enabled=False).frame_sampler().take(frame(0.0))


def test_live_session_samples_frames_but_traces_every_sentence(tmp_path: Path) -> None:
    spans, snap, _ = run_live(tmp_path, MockBackend(faults=["bad_json", "ok"]), frames=40, sample_s=1.0)
    frames = [sp for sp in spans if sp.name == "frame" and sp.parent is None]
    assert snap["frames"]["received"] == 40
    assert 1 <= len(frames) <= 2                                # 40 frame trong ~0,2 s -> 1 trace (lấy mẫu)
    assert [sp.name for sp in spans].count("sentence") == 1
    assert [sp.name for sp in spans].count("llm.attempt") == 2  # lần 1 lỗi + retry: cả hai có span
