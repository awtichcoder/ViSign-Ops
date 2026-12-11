"""Máy chủ live (FastAPI + WebSocket). CHỈ chạy cục bộ: bind loopback, kiểm tra Host và Origin.

    python -m backend.live            # http://127.0.0.1:8000

Giao thức /ws:
- client -> server, nhị phân: 8 byte mốc thời gian (float64 little-endian, ms, performance.now()) + JPEG.
- client -> server, văn bản JSON: {"type": "end_sentence"} | {"type": "client_stats", ...} | {"type": "reset"}.
- server -> client, JSON: hello | keypoints | gloss | sentence | stats | warning | alert.
Mỗi lúc chỉ một phiên (một camera); kết nối thứ hai bị từ chối.

GĐ5: /api/monitor (số liệu dashboard + cảnh báo + mốc so sánh), /monitor.html (trang dashboard). Telemetry (trace
OpenTelemetry -> Phoenix cục bộ) và Monitor dùng chung cho mọi phiên của tiến trình.
"""

from __future__ import annotations

import asyncio
import struct
import time
from collections.abc import Callable
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from backend.compose.composer import SentenceComposer
from backend.config import LOOPBACK_HOSTS, ROOT, Settings, get_settings
from backend.live.pipeline import Extractor
from backend.live.session import LiveSession, TraceLog
from backend.observability.monitor import Monitor, load_monitor
from backend.observability.tracing import Telemetry
from backend.schemas.translation import SCHEMA_VERSION
from backend.recognition.bundle import Predictor, configure_inference_threads, find_bundle, load_bundle
from backend.vocab import load_vocab

DIST = ROOT / "frontend" / "dist"
HEADER = struct.Struct("<d")
STATS_INTERVAL_S = 1.0


def origin_allowed(origin: str | None) -> bool:
    """Chỉ trang chạy trên máy (127.0.0.1 / localhost, mọi cổng) được mở WebSocket. Không có Origin = không phải
    trình duyệt (test, script) -> cho phép."""
    if origin is None:
        return True
    host = urlparse(origin).hostname or ""
    return host.lower() in LOOPBACK_HOSTS


def create_app(settings: Settings | None = None, predictor: Predictor | None = None,
               composer: SentenceComposer | None = None,
               extractor_factory: Callable[[], Extractor] | None = None,
               extra_hosts: tuple[str, ...] = (), telemetry: Telemetry | None = None,
               monitor: Monitor | None = None) -> FastAPI:
    s = settings or get_settings()
    configure_inference_threads()
    state: dict[str, Any] = {"session": None, "telemetry": telemetry, "monitor": monitor}

    def get_telemetry() -> Telemetry:
        if state["telemetry"] is None:
            state["telemetry"] = Telemetry.from_settings(s)
        return state["telemetry"]

    def get_monitor() -> Monitor:
        if state["monitor"] is None:
            c = get_composer()
            price, source = c.client.price
            state["monitor"] = load_monitor(s, {"model": c.client.model, "input_per_1m": price.input_per_1m,
                                                "output_per_1m": price.output_per_1m, "source": source})
        return state["monitor"]

    def run_labels() -> dict[str, Any]:
        """Thuộc tính chung của mọi span và mọi dòng cảnh báo."""
        p, c = get_predictor(), get_composer()
        model, prompt = p.config.version, c.prompt_version
        return {
            "visign.version": f"{model}+prompt-{prompt}+schema-{SCHEMA_VERSION}",
            "visign.version.model": model, "visign.version.prompt": prompt, "visign.version.schema": SCHEMA_VERSION,
            "visign.version.vocab": load_vocab().version,
            "llm.backend": c.client.backend_kind, "llm.model": c.client.model,
            "validation.level": c.validation_level,
            "frame.config.width": s.live_width, "frame.config.height": s.live_height,
            "frame.config.jpeg_quality": s.live_jpeg_quality, "frame.config.max_fps": s.live_max_fps,
        }

    def get_predictor() -> Predictor:
        if state.get("predictor") is None:
            state["predictor"] = predictor or load_bundle(s.live_bundle or find_bundle("lstm"))
        return state["predictor"]

    def get_composer() -> SentenceComposer:
        if state.get("composer") is None:
            state["composer"] = composer or SentenceComposer.from_settings(s)
            state["composer"].telemetry = get_telemetry()
        return state["composer"]

    app = FastAPI(title="ViSign Ops live", docs_url=None, redoc_url=None, openapi_url=None)
    # chống DNS rebinding: trang lạ trỏ tên miền về 127.0.0.1 không gọi được API
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "[::1]", *extra_hosts])

    @app.get("/api/config")
    def config() -> JSONResponse:
        p = get_predictor()
        c = get_composer()
        return JSONResponse({
            "frame": {"width": s.live_width, "height": s.live_height, "jpeg_quality": s.live_jpeg_quality,
                      "max_fps": s.live_max_fps},
            "model": p.config.version, "labels": [g for g in p.labels if not g.startswith("_")],
            "llm_backend": c.client.backend_kind, "llm_model": c.client.model, "prompt_version": c.prompt_version,
            "validation_level": c.validation_level, "vocab": load_vocab().labels,
        })

    @app.get("/api/monitor")
    def monitor_api(window: float | None = Query(default=None, gt=0, le=900)) -> JSONResponse:
        m = get_monitor()
        tel = get_telemetry()
        if not m.labels:
            m.set_labels(run_labels())
        snap = m.snapshot(window)
        snap["phoenix"] = {"enabled": tel.enabled and tel.otlp, "up": tel.phoenix_up(),
                           "url": _phoenix_ui(s.otel_endpoint), "project": s.otel_project,
                           "frame_sample_every": tel.sample_every}
        snap["session_active"] = state["session"] is not None
        return JSONResponse(snap)

    @app.get("/api/monitor/baselines")
    def baselines_api() -> JSONResponse:
        from backend.observability.baselines import load_baselines

        return JSONResponse(load_baselines())

    @app.get("/api/stats")
    def stats() -> JSONResponse:
        sess: LiveSession | None = state["session"]
        return JSONResponse({"active": sess is not None, **(sess.stats() if sess else {})})

    @app.websocket("/ws")
    async def ws(websocket: WebSocket) -> None:
        if not origin_allowed(websocket.headers.get("origin")):
            await websocket.close(code=1008, reason="origin không phải máy cục bộ")
            return
        if state["session"] is not None:
            await websocket.accept()
            await websocket.send_json({"type": "warning", "message": "đang có phiên khác dùng camera"})
            await websocket.close(code=1013)
            return
        await websocket.accept()
        loop = asyncio.get_running_loop()
        out: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)

        def emit(msg: dict[str, Any]) -> None:   # gọi từ luồng MediaPipe / ghép câu
            if msg["type"] == "keypoints":
                msg["_enq"] = time.perf_counter()
            def put() -> None:
                if out.full() and msg["type"] == "keypoints":
                    return                      # client chậm: bỏ khung vẽ, giữ gloss/câu
                out.put_nowait(msg)
            loop.call_soon_threadsafe(put)

        await asyncio.to_thread(get_predictor)
        mon = await asyncio.to_thread(get_monitor)
        tel = get_telemetry()
        labels = await asyncio.to_thread(run_labels)
        tel.set_common(labels)
        mon.set_labels(labels)
        sess = LiveSession(s, get_predictor(), get_composer(), emit, extractor_factory=extractor_factory,
                           trace=TraceLog(s.live_trace_path), telemetry=tel, monitor=mon)
        state["session"] = sess

        def on_alert(rec: dict[str, Any]) -> None:       # cảnh báo cũng hiện ở trang live
            emit({"type": "alert", **{k: rec.get(k) for k in ("rule", "state", "severity", "message", "detail")}})

        mon.listeners.append(on_alert)
        try:
            await asyncio.to_thread(sess.start)
            await websocket.send_json({"type": "hello", "model": sess.predictor.config.version})

            async def sender() -> None:
                stats = sess.pipeline.stats
                while True:
                    msg = await out.get()
                    recv, enq = msg.pop("_recv", None), msg.pop("_enq", None)   # trường nội bộ, không gửi đi
                    tl, sid = msg.pop("_tl", None), msg.pop("_sid", None)
                    t0 = time.perf_counter()
                    await websocket.send_json(msg)
                    t1 = time.perf_counter()
                    if enq is not None:
                        stats.record("ws_queue", (t0 - enq) * 1000)
                        stats.record("ws_send", (t1 - t0) * 1000)
                        if recv:
                            stats.record("backend_total", (t1 - recv) * 1000)
                        if tl is not None:
                            sess.frame_sent(tl, enq, t0, t1)
                    if sid is not None:
                        sess.sentence_sent(sid, t0, t0, t1)

            async def ticker() -> None:
                while True:
                    await asyncio.sleep(STATS_INTERVAL_S)
                    await asyncio.to_thread(sess.tick)

            tasks = [asyncio.create_task(sender()), asyncio.create_task(ticker())]
            try:
                while True:
                    msg = await websocket.receive()
                    if msg["type"] == "websocket.disconnect":
                        break
                    if msg.get("bytes") is not None:
                        data = msg["bytes"]
                        if len(data) <= HEADER.size:
                            continue
                        (ts,) = HEADER.unpack_from(data)
                        sess.on_frame_bytes(data[HEADER.size:], int(ts))
                    elif msg.get("text"):
                        await _on_text(sess, msg["text"])
            finally:
                for t in tasks:
                    t.cancel()
        except WebSocketDisconnect:
            pass
        finally:
            state["session"] = None
            if on_alert in mon.listeners:
                mon.listeners.remove(on_alert)
            await asyncio.to_thread(sess.close)

    if DIST.exists():
        app.mount("/", StaticFiles(directory=DIST, html=True), name="ui")
    else:
        @app.get("/")
        def no_ui() -> HTMLResponse:
            return HTMLResponse("<p>Chưa build giao diện: <code>cd frontend && npm install && npm run build</code></p>")

    return app


async def _on_text(sess: LiveSession, text: str) -> None:
    import json

    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        return
    kind = msg.get("type")
    if kind == "end_sentence":
        await asyncio.to_thread(sess.end_sentence)
    elif kind == "client_stats":
        sess.on_client_stats(msg)


def _phoenix_ui(endpoint: str) -> str:
    u = urlparse(endpoint)
    return f"{u.scheme}://{u.hostname}:{u.port or 80}/"


def run(settings: Settings | None = None) -> None:
    """Chạy máy chủ. Từ chối mọi địa chỉ không phải loopback (kiểm tra lại ở đây, không chỉ ở Settings)."""
    import uvicorn

    s = settings or get_settings()
    if s.live_host not in LOOPBACK_HOSTS:
        raise ValueError("live_host phải là loopback")
    host = "127.0.0.1" if s.live_host == "localhost" else s.live_host
    print(f"ViSign live: http://{'127.0.0.1' if host == '127.0.0.1' else '[::1]'}:{s.live_port}  (chỉ máy này truy cập được)")
    uvicorn.run(create_app(s), host=host, port=s.live_port, log_level="warning", access_log=False,
                ws_max_size=s.live_max_frame_kb * 1024 + HEADER.size + 64)


__all__ = ["create_app", "origin_allowed", "run"]
