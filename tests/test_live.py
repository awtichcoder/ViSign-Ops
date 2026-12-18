"""GĐ4 live: bind chỉ loopback, Host/Origin, hàng đợi 1 frame (bỏ frame cũ), frame không ra đĩa/log, WebSocket."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.compose import SentenceComposer, TranslationCache
from backend.config import Settings
from backend.keypoints.normalize import RawParts
from backend.live import server as live_server
from backend.live.frames import FrameConfig, decode_jpeg, encode_jpeg, prepare
from backend.live.pipeline import KeypointPipeline, LatestSlot
from backend.live.server import HEADER, create_app, origin_allowed
from backend.live.session import LiveSession
from backend.llm.client import LLMClient
from backend.llm.mock import MockBackend
from backend.recognition.bundle import StreamParams
from backend.validation_log import ValidationLogger

# ---- địa chỉ bind --------------------------------------------------------------------------------

def test_default_bind_is_loopback() -> None:
    assert Settings(_env_file=None).live_host == "127.0.0.1"  # type: ignore[call-arg]


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::", "example.com", ""])
def test_non_loopback_bind_rejected(host: str) -> None:
    with pytest.raises(Exception, match="LIVE_HOST"):
        Settings(_env_file=None, live_host=host)  # type: ignore[call-arg]


def test_run_binds_loopback_and_refuses_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, Any]] = []
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: calls.append(kw))
    monkeypatch.setattr(live_server, "create_app", lambda s: object())
    live_server.run(Settings(_env_file=None))  # type: ignore[call-arg]
    live_server.run(Settings(_env_file=None, live_host="localhost"))  # type: ignore[call-arg]
    assert [c["host"] for c in calls] == ["127.0.0.1", "127.0.0.1"]
    bad = Settings(_env_file=None).model_copy(update={"live_host": "0.0.0.0"})  # type: ignore[call-arg]
    with pytest.raises(ValueError):                   # vượt qua validator bằng model_copy vẫn bị chặn
        live_server.run(bad)
    assert len(calls) == 2


def test_origin_check() -> None:
    assert origin_allowed(None) and origin_allowed("http://127.0.0.1:5173") and origin_allowed("http://localhost:8000")
    assert not origin_allowed("https://evil.example") and not origin_allowed("http://127.0.0.1.evil.example")


# ---- hàng đợi 1 frame ------------------------------------------------------------------------------

class FakeExtractor:
    """Giả MediaPipe: chậm `delay` giây/frame, trả một người có hai vai và tay phải."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.seen: list[int] = []

    def process(self, frame_bgr: np.ndarray, ts: int) -> RawParts:
        time.sleep(self.delay)
        self.seen.append(ts)
        pose = np.zeros((25, 3), np.float32)
        pose[:, :2] = 0.5
        pose[11, :2], pose[12, :2] = (0.6, 0.55), (0.4, 0.55)
        pose[0, :2] = (0.5, 0.35)
        hand = np.full((21, 3), 0.5, np.float32)
        hand[:, 0] += (ts % 1000) / 10000           # tay dịch chuyển: đang ký
        hand[:, 1] = np.linspace(0.6, 0.7, 21)
        return RawParts(pose=pose, face=None, left_hand=None, right_hand=hand)

    def close(self) -> None:
        pass


def jpeg(seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    return encode_jpeg(rng.integers(0, 255, (90, 160, 3), dtype=np.uint8), 80)


def test_latest_slot_keeps_only_newest() -> None:
    slot = LatestSlot()
    from backend.live.pipeline import FrameIn

    assert not slot.put(FrameIn(b"a", 1, 0.0))
    assert slot.put(FrameIn(b"b", 2, 0.0)) and slot.put(FrameIn(b"c", 3, 0.0))
    item = slot.take(0.01)
    assert item is not None and item.ts_ms == 3 and slot.dropped == 2 and slot.take(0.01) is None


def test_pipeline_drops_stale_frames_and_processes_latest() -> None:
    fake = FakeExtractor(delay=0.03)
    done = threading.Event()
    results: list[int] = []

    def on_result(r: Any) -> None:
        results.append(r.ts_ms)
        if r.ts_ms == 290:
            done.set()

    pipe = KeypointPipeline(on_result, extractor_factory=lambda: fake).start()
    data = jpeg()
    for i in range(30):                    # 30 frame trong ~60 ms, MediaPipe giả cần 30 ms/frame
        pipe.submit(data, i * 10)
        time.sleep(0.002)
    assert done.wait(3.0)
    pipe.stop()
    snap = pipe.snapshot()
    assert results[-1] == 290                                  # frame MỚI NHẤT luôn được xử lý
    assert snap["frames_dropped"] > 10 and results == sorted(results)
    assert snap["frames_received"] == snap["frames_processed"] + snap["frames_dropped"]


def test_pipeline_bad_jpeg_reports_size_only() -> None:
    errors: list[str] = []
    pipe = KeypointPipeline(lambda r: None, extractor_factory=FakeExtractor, on_error=errors.append).start()
    pipe.submit(b"\x00" * 50 + b"SECRETPIXELS", 1)
    time.sleep(0.3)
    pipe.stop()
    assert pipe.snapshot()["decode_errors"] == 1 and "62 byte" in errors[0] and "SECRET" not in errors[0]


def test_frame_prepare_matches_live_path() -> None:
    img = np.random.default_rng(1).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    out = prepare(img, FrameConfig(640, 360, 80))
    assert out.shape == (360, 640, 3)
    assert prepare(img, FrameConfig(640, 360, None)).shape == (360, 640, 3)
    with pytest.raises(ValueError):
        decode_jpeg(b"not a jpeg")


# ---- phiên live: frame không ra đĩa / log ---------------------------------------------------------

class FakePredictor:
    """Phát "bạn", rồi blank, rồi "hiểu" (đủ để gom thành một câu 2 gloss)."""

    def __init__(self) -> None:
        self.labels = ["bạn", "hiểu", "_blank"]
        self.blank_index = 2
        self.config = SimpleNamespace(stream=StreamParams(stride_ms=100, n_stable=1, threshold=0.5), version="fake-v1")
        self.calls = 0

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        self.calls += 1
        k = 0 if self.calls <= 2 else (2 if self.calls == 3 else 1)
        p = np.full((1, 3), 0.05, np.float32)
        p[0, k] = 0.9
        return p


def live_settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, mock_llm=True, live_trace_path=tmp_path / "logs" / "live_trace.jsonl",  # type: ignore[call-arg]
                    live_keypoint_log_path=tmp_path / "logs" / "kp.jsonl",
                    compose_log_path=tmp_path / "logs" / "compose.jsonl",
                    release_state_path=tmp_path / "logs" / "release_state.json",
                    rollback_log_path=tmp_path / "logs" / "rollbacks.jsonl")


def mock_composer(s: Settings, tmp_path: Path) -> SentenceComposer:
    return SentenceComposer(LLMClient(MockBackend(), s), s, cache=TranslationCache(8),
                            logger=ValidationLogger(tmp_path / "logs" / "compose.jsonl", "compose"))


def test_session_never_writes_frames(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def forbidden(*a: object, **k: object) -> None:
        raise AssertionError("không được ghi frame ra đĩa")

    monkeypatch.setattr(cv2, "imwrite", forbidden)
    monkeypatch.setattr(np, "save", forbidden)
    s = live_settings(tmp_path)
    msgs: list[dict[str, Any]] = []
    sess = LiveSession(s, FakePredictor(), mock_composer(s, tmp_path), msgs.append,  # type: ignore[arg-type]
                       extractor_factory=FakeExtractor).start()
    frames = [jpeg(i) for i in range(5)]
    for i in range(40):
        sess.on_frame_bytes(frames[i % 5], i * 100)
        time.sleep(0.01)
    time.sleep(0.2)
    sess.end_sentence()
    sess.close()
    types = {m["type"] for m in msgs}
    assert {"keypoints", "gloss", "sentence"} <= types
    files = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert files and all(p.suffix == ".jsonl" for p in files)          # chỉ log/trace dạng văn bản
    blob = b"".join(p.read_bytes() for p in files)
    for f in frames:
        assert f[:64] not in blob
    assert b"\xff\xd8\xff" not in blob and b"/9j/" not in blob          # không có JPEG thô hay base64
    trace = [json.loads(x) for x in (tmp_path / "logs" / "live_trace.jsonl").read_text("utf-8").splitlines()]
    assert trace[0]["frames.dropped"] >= 0 and "frames.dropped_since_last" in trace[0]
    assert trace[0]["llm.backend"] == "mock" and trace[0]["sentence.end_reason"] == "button"
    for stage in ("wait", "decode", "mediapipe", "validate", "features", "model"):   # thời gian từng bước
        assert trace[0][f"stage.{stage}.ms_p50"] >= 0 and f"stage.{stage}.ms_p95" in trace[0]
    assert all("_recv" not in m for m in msgs if m["type"] == "sentence")
    sentence = next(m for m in msgs if m["type"] == "sentence")
    assert sentence["glosses"] == ["bạn", "hiểu"] and json.dumps(sentence).count("/9j/") == 0


# ---- máy chủ: Host, Origin, WebSocket --------------------------------------------------------------

@pytest.fixture()
def client(tmp_path: Path) -> TestClient:
    s = live_settings(tmp_path)
    app = create_app(s, predictor=FakePredictor(), composer=mock_composer(s, tmp_path),  # type: ignore[arg-type]
                     extractor_factory=FakeExtractor, extra_hosts=("testserver",))
    return TestClient(app)


def test_host_header_must_be_local(client: TestClient) -> None:
    assert client.get("/api/config").status_code == 200
    assert client.get("/api/config", headers={"host": "evil.example"}).status_code == 400
    cfg = client.get("/api/config").json()
    assert cfg["llm_backend"] == "mock" and cfg["frame"]["width"] == 1280 and "bạn" in cfg["labels"]


def test_health_contract_for_observant_ai(client: TestClient) -> None:
    """GET /health theo hợp đồng quan sát của ObservantAI: status + service + checks, không cần phiên nào."""
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["service"] == "visign"
    assert body["checks"] == {"model": "ok", "llm": "mock", "session": "idle", "alerts_active": 0}
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


def test_health_degraded_only_on_critical_alert(tmp_path: Path) -> None:
    s = live_settings(tmp_path)
    active: list[dict] = [{"rule": "daily_tokens", "severity": "warning"}]
    mon = SimpleNamespace(engine=SimpleNamespace(snapshot=lambda: {"active": active}))
    app = create_app(s, predictor=FakePredictor(), composer=mock_composer(s, tmp_path),  # type: ignore[arg-type]
                     extractor_factory=FakeExtractor, extra_hosts=("testserver",), monitor=mon)  # type: ignore[arg-type]
    client = TestClient(app)
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["checks"]["alerts_active"] == 1      # warning: chưa phải sự cố
    active.append({"rule": "e2e_frame_latency", "severity": "critical"})
    body = client.get("/health").json()
    assert body["status"] == "degraded" and body["checks"]["alerts_critical"] == ["e2e_frame_latency"]


def test_ws_rejects_foreign_origin(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as ei:
        with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    assert ei.value.code == 1008


def test_ws_end_to_end_and_single_session(client: TestClient) -> None:
    with client.websocket_connect("/ws", headers={"origin": "http://127.0.0.1:5173"}) as ws:
        assert ws.receive_json()["type"] == "hello"
        with client.websocket_connect("/ws") as ws2:                   # phiên thứ hai bị từ chối
            assert "phiên khác" in ws2.receive_json()["message"]
        for i in range(30):
            ws.send_bytes(HEADER.pack(float(i * 100)) + jpeg(i % 3))
            time.sleep(0.005)
        ws.send_text(json.dumps({"type": "client_stats", "fps_camera": 30, "fps_sent": 15, "skipped": 3,
                                "encode_ms_p50": 4.2}))
        seen: dict[str, dict[str, Any]] = {}
        for _ in range(400):
            m = ws.receive_json()
            seen.setdefault(m["type"], m)
            if m["type"] == "gloss" and m["gloss"] == "hiểu":
                ws.send_text(json.dumps({"type": "end_sentence"}))
            if m["type"] == "sentence":
                break
        assert seen["sentence"]["glosses"] == ["bạn", "hiểu"]
        assert seen["sentence"]["trace"]["client.skipped"] == 3
        assert "stage.ws_send.ms_p50" in seen["sentence"]["trace"]
        assert seen["sentence"]["trace"]["client.encode_ms_p50"] == 4.2
        assert "stage.backend_total.ms_p95" in seen["sentence"]["trace"]
        assert "_recv" not in seen["keypoints"] and "_enq" not in seen["keypoints"]   # trường nội bộ không gửi đi
        assert {"keypoints", "gloss"} <= set(seen)
