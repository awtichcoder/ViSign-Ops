"""Một phiên live (một kết nối WebSocket): frame JPEG -> keypoint -> gloss -> câu.

    luồng WS ──submit──► LatestSlot(1) ──► luồng MediaPipe ──► KeypointValidator ──► OnlineRecognizer
                                                                     │                        │ gloss
                                                                     ▼                        ▼
                                                        tin "keypoints" (vẽ khung)     SentenceBuffer ─► SentenceComposer
                                                                                       (luồng ghép câu riêng, LLM không chặn MediaPipe)

Mọi tin gửi client đi qua `emit` (đặt vào hàng đợi asyncio của kết nối). Trace mỗi câu gồm thuộc tính ghép câu
(llm_backend, model, prompt_version, validation_level…) và số liệu pipeline (frame nhận/xử lý/BỊ BỎ, FPS),
ghi JSON lines vào LIVE_TRACE_PATH. Không có nội dung frame trong tin, log hay trace.

GĐ5: mỗi frame có một FrameTimeline (chỉ mốc thời gian) đi kèm tin "keypoints" (trường nội bộ `_tl`); máy chủ gửi
xong thì gọi `frame_sent` -> Monitor (số liệu, cảnh báo) + span OpenTelemetry (lấy mẫu). Mỗi câu là một trace
`sentence` (gom câu -> ghép câu -> các lần gọi LLM -> gửi), kết thúc ở `sentence_sent`.

GĐ6: mỗi phiên chạy MỘT phiên bản (stable hoặc canary, chọn lúc mở phiên, giữ tới khi đóng). Nhãn phiên bản gắn vào
span gốc (frame, câu) và mục trace; số liệu frame/câu/gloss của phiên được báo cho ReleaseManager để so canary với
stable.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from backend.compose.buffer import SentenceBuffer
from backend.compose.composer import SentenceComposer
from backend.config import Settings
from backend.keypoints.normalize import RawParts, join_raw
from backend.keypoints.validator import KeypointValidator
from backend.live.pipeline import Extractor, FrameResult, KeypointPipeline
from backend.observability.monitor import Monitor
from backend.observability.tracing import NOOP, FrameTimeline, SpanHandle, Telemetry, _NullSpan
from backend.release.manager import ReleaseManager, Version
from backend.recognition.bundle import Predictor
from backend.recognition.online import OnlineRecognizer
from backend.schemas.gloss import GlossPrediction
from backend.validation_log import ValidationLogger

STATS_TRACE_S = 10.0       # ghi một mục "live_stats" vào trace mỗi 10 s khi đang có frame
ACTIVITY_MOVE = 0.008      # cổ tay dịch > 0.8% khung hình giữa hai frame xử lý = đang ký (giữ câu chưa kết thúc)
EMPTY = join_raw(RawParts(None, None, None, None))


def _xy(block: np.ndarray | None, digits: int = 3) -> list[float] | None:
    return None if block is None else np.round(block[:, :2], digits).reshape(-1).tolist()


class TraceLog:
    """Ghi trace (JSON lines). GĐ5 sẽ gửi cùng các thuộc tính này lên OpenTelemetry/Phoenix."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, name: str, attrs: dict[str, Any]) -> None:
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "span": name, **attrs}
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


class LiveSession:
    def __init__(self, settings: Settings, predictor: Predictor, composer: SentenceComposer,
                 emit: Callable[[dict[str, Any]], None], extractor_factory: Callable[[], Extractor] | None = None,
                 trace: TraceLog | None = None, validate_keypoints: bool = True,
                 telemetry: Telemetry | None = None, monitor: Monitor | None = None, session_id: str | None = None,
                 version: Version | None = None, release: ReleaseManager | None = None) -> None:
        self.settings = settings
        self.predictor = predictor
        self.composer = composer
        self.emit = emit
        self.trace = trace or TraceLog(settings.live_trace_path)
        logger = ValidationLogger(settings.live_keypoint_log_path, stage="keypoint", version="live", min_interval_s=1.0)
        self.validator = KeypointValidator(logger, enabled=validate_keypoints)
        self.buffer = SentenceBuffer()
        self.recognizer: OnlineRecognizer | None = None
        self.aspect: float | None = None
        self.pipeline = KeypointPipeline(self._on_frame, extractor_factory, on_error=self._on_error)
        self._compose_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="compose")
        self._lock = threading.Lock()
        self._prev_wrists: dict[str, np.ndarray] = {}
        self._last_ts = 0
        self._last_recv = time.monotonic()
        self._dropped_at_last_sentence = 0
        self.client_stats: dict[str, Any] = {}
        self.sentences = 0
        self.session_id = session_id or secrets.token_hex(4)   # gom các mục trace của cùng một phiên (tools/live_report.py)
        self.version = version
        self.release = release
        self.version_labels: dict[str, Any] = version.labels() if version is not None else {}
        self._started = time.monotonic()
        self._last_stats_trace = time.monotonic()
        self._processed_at_last_trace = 0
        self.telemetry = telemetry or NOOP
        self.monitor = monitor
        self._sentence_start: float | None = None          # perf_counter lúc gloss đầu tiên của câu đang gom
        self._open: dict[int, tuple[SpanHandle | _NullSpan, float]] = {}   # câu chờ gửi: id -> (span gốc, lúc kết thúc câu)
        self._open_lock = threading.Lock()
        self._next_sentence = 0
        self._decode_errors_seen = 0
        self._frame_sampler = self.telemetry.frame_sampler()     # chỉ span frame lấy mẫu; câu/LLM luôn 100%

    # ---- vòng đời -----------------------------------------------------------------------------
    def start(self) -> "LiveSession":
        self.pipeline.start()
        return self

    def close(self) -> None:
        self.pipeline.stop()
        self._compose_pool.shutdown(wait=True, cancel_futures=False)
        with self._open_lock:                           # câu chưa kịp gửi (mất kết nối): vẫn đóng span
            pending, self._open = list(self._open.values()), {}
        for span, _ in pending:
            span.set({"ws.sent": False})
            span.end()
        if self.pipeline.stats.received:
            self.trace.write("session_end", self.pipeline_attrs())

    # ---- từ client ------------------------------------------------------------------------------
    def on_frame_bytes(self, data: bytes, ts_ms: int) -> None:
        if len(data) > self.settings.live_max_frame_kb * 1024:
            self._on_error(f"frame quá lớn ({len(data)} byte), bỏ qua")
            return
        self._last_recv = time.monotonic()
        dropped = self.pipeline.submit(data, ts_ms)
        if self.monitor is not None:
            self.monitor.frame_received(dropped)

    def end_sentence(self) -> None:
        """Nút "kết thúc câu"."""
        with self._lock:
            glosses = self.buffer.flush()
            start = self._take_sentence_start()
        if glosses:
            self._compose_async(glosses, "button", start)

    def tick(self) -> None:
        """Gọi định kỳ (kể cả khi không có frame): kết thúc câu khi dừng ký > 1.5 s; gửi số liệu."""
        now_client = self._last_ts + int((time.monotonic() - self._last_recv) * 1000)
        with self._lock:
            glosses = self.buffer.poll(now_client)
            start = self._take_sentence_start() if glosses else None
        if glosses:
            self._compose_async(glosses, "pause", start)
        self.emit({"type": "stats", **self.stats()})
        if self.monitor is not None:
            errs = self.pipeline.stats.decode_errors
            for _ in range(errs - self._decode_errors_seen):
                self.monitor.decode_error()
            self._decode_errors_seen = errs
            self.monitor.tick()
        if self.release is not None:
            self.release.check()
        now = time.monotonic()
        if now - self._last_stats_trace >= STATS_TRACE_S:
            processed = self.pipeline.stats.processed
            if processed > self._processed_at_last_trace:
                self.trace.write("live_stats", self.pipeline_attrs())
            self._last_stats_trace, self._processed_at_last_trace = now, processed

    def stats(self) -> dict[str, Any]:
        s = self.pipeline.snapshot()
        v = self.validator.stats
        return {**s, "keypoint_rejected": v.rejected, "keypoint_total": v.total, "sentences": self.sentences,
                "client": self.client_stats}

    def pipeline_attrs(self) -> dict[str, Any]:
        """Số liệu pipeline cho trace (không có nội dung frame, gloss hay câu)."""
        pipe = self.pipeline.snapshot()
        v = self.validator.stats
        return {
            "session.id": self.session_id, "session.seconds": round(time.monotonic() - self._started, 1),
            **{k: self.version_labels[k] for k in ("release.name", "visign.version") if k in self.version_labels},
            "model.version": self.predictor.config.version,
            "frame.width": self.client_stats.get("width"), "frame.height": self.client_stats.get("height"),
            "frame.config": f"{self.settings.live_width}x{self.settings.live_height}_q{self.settings.live_jpeg_quality}"
                            f"@{self.settings.live_max_fps:g}",
            "frames.received": pipe["frames_received"], "frames.processed": pipe["frames_processed"],
            "frames.dropped": pipe["frames_dropped"], "frames.decode_errors": pipe["decode_errors"],
            "fps.processed": pipe["fps_processed"], "fps.in": pipe["fps_in"],
            "mediapipe.ms_p50": pipe["mediapipe_ms_p50"], "mediapipe.ms_p95": pipe["mediapipe_ms_p95"],
            **{f"stage.{k}.ms_{q}": v_[q] for k, v_ in pipe["stages_ms"].items() for q in ("p50", "p95")},
            "keypoint.rejected": v.rejected, "keypoint.total": v.total, "sentences": self.sentences,
            "client.fps_camera": self.client_stats.get("fps_camera"), "client.fps_sent": self.client_stats.get("fps_sent"),
            "client.skipped": self.client_stats.get("skipped"),
            "client.encode_ms_p50": self.client_stats.get("encode_ms_p50"),
        }

    # ---- luồng MediaPipe --------------------------------------------------------------------------
    def _on_error(self, msg: str) -> None:
        self.emit({"type": "warning", "message": msg})

    def _on_frame(self, r: FrameResult) -> None:
        aspect = r.width / r.height
        if self.recognizer is None or self.aspect is None or abs(aspect - self.aspect) > 1e-3:
            self.recognizer = OnlineRecognizer(self.predictor, aspect=aspect)    # đổi cỡ camera: bắt đầu lại
            self.aspect = aspect
        stats = self.pipeline.stats
        t0 = time.perf_counter()
        frame = self.validator.check(r.parts, r.ts_ms, aspect)
        t1 = time.perf_counter()
        stats.record("validate", (t1 - t0) * 1000)
        raw = join_raw(r.parts) if frame is not None else EMPTY       # frame bị cổng xác thực loại = không thấy người
        self.recognizer.last_timing = self.recognizer.last_marks = None
        pred = self.recognizer.push(raw, r.ts_ms)
        if self.recognizer.last_timing is not None:                    # frame này có chạy mô hình
            for k, ms in self.recognizer.last_timing.items():
                stats.record(k, ms)
        marks = self.recognizer.last_marks
        take, decoded, mp_done = r.marks
        tl = FrameTimeline(ts_ms=r.ts_ms, recv=r.recv, take=take or r.recv, decoded=decoded or r.recv,
                           mp_done=mp_done or r.recv, validate=(t0, t1),
                           features=(marks[0], marks[1]) if marks else None,
                           model=(marks[1], marks[2]) if marks else None, valid=frame is not None,
                           width=r.width, height=r.height,
                           gloss=pred.gloss if pred is not None else None,
                           confidence=round(pred.confidence, 3) if pred is not None else None)
        self._last_ts = r.ts_ms
        moving = self._hands_moving(r.parts)
        self.emit({"type": "keypoints", "ts": r.ts_ms, "valid": frame is not None, "pose": _xy(r.parts.pose),
                   "left_hand": _xy(r.parts.left_hand), "right_hand": _xy(r.parts.right_hand),
                   "mediapipe_ms": round(r.mediapipe_ms, 1), "_recv": r.recv, "_tl": tl})
        full = None
        start = None
        with self._lock:
            if moving:
                self.buffer.mark_activity(r.ts_ms)
            if pred is not None:
                if len(self.buffer) == 0:
                    self._sentence_start = time.perf_counter()
                full = self.buffer.add(pred)
                if full:
                    start = self._take_sentence_start()
            pending = len(self.buffer)
        if pred is not None:
            if self.monitor is not None:
                self.monitor.gloss(pred.gloss)
            if self.release is not None and self.version is not None:
                self.release.observe_gloss(self.version.name, float(pred.confidence), self.session_id)
            self.emit({"type": "gloss", "gloss": pred.gloss, "confidence": round(pred.confidence, 3),
                       "uncertain": pred.confidence < self.settings.compose_uncertain_below, "pending": pending,
                       "window_end_ms": pred.window_end_ms})
        if full:
            self._compose_async(full, "max_glosses", start)

    def frame_sent(self, tl: FrameTimeline, enq: float, send_start: float, send_end: float) -> None:
        """Máy chủ đã gửi xong tin keypoints của frame: ghi số liệu + span (lấy mẫu)."""
        tl.enq, tl.send = enq, (send_start, send_end)
        if self.monitor is not None:
            self.monitor.frame_done(tl)
        if self.release is not None and self.version is not None:
            self.release.observe_frame(self.version.name, tl.total_ms, self.session_id)
        if self._frame_sampler.take(tl):
            self.telemetry.frame_trace(tl, {"session.id": self.session_id, **self.version_labels})

    def on_client_stats(self, stats: dict[str, Any]) -> None:
        self.client_stats = {k: stats.get(k) for k in ("fps_camera", "fps_sent", "skipped", "encode_ms_p50",
                                                          "width", "height", "e2e_ms_p50", "e2e_ms_p95")}
        if self.monitor is not None:
            self.monitor.client_stats(self.client_stats)

    def _take_sentence_start(self) -> float | None:
        """Gọi khi đang giữ self._lock, lúc câu vừa kết thúc."""
        start, self._sentence_start = self._sentence_start, None
        return start

    def _hands_moving(self, parts: RawParts) -> bool:
        moving = False
        for side, hand in (("l", parts.left_hand), ("r", parts.right_hand)):
            if hand is None:
                self._prev_wrists.pop(side, None)
                continue
            wrist = hand[0, :2]
            prev = self._prev_wrists.get(side)
            moving |= prev is None or float(np.linalg.norm(wrist - prev)) > ACTIVITY_MOVE
            self._prev_wrists[side] = wrist
        return moving

    # ---- ghép câu (luồng riêng) ---------------------------------------------------------------------
    def _compose_async(self, glosses: list[GlossPrediction], reason: str, start: float | None = None) -> None:
        self._compose_pool.submit(self._compose, glosses, reason, start, time.perf_counter())

    def _compose(self, glosses: list[GlossPrediction], reason: str, start: float | None = None,
                 flushed: float | None = None) -> None:
        tel = self.telemetry
        flushed = flushed or time.perf_counter()
        start = min(start or flushed, flushed)
        root = tel.start_root("sentence", start, {
            "openinference.span.kind": "CHAIN", "session.id": self.session_id, "sentence.end_reason": reason,
            "sentence.glosses": len(glosses), **self.version_labels,
            **({"input.value": " | ".join(g.gloss for g in glosses)} if tel.capture_text else {})})
        tel.record("sentence.buffer", root, start, flushed, {"sentence.end_reason": reason,
                                                            "sentence.glosses": len(glosses)})
        try:
            with tel.use(root):
                res = self.composer.compose(glosses)
        except Exception as e:  # noqa: BLE001
            root.error(f"ghép câu lỗi: {type(e).__name__}")
            root.end()
            if self.release is not None and self.version is not None:
                self.release.observe_sentence(self.version.name, None, (time.perf_counter() - flushed) * 1000,
                                              self.session_id)
            self._on_error(f"ghép câu lỗi: {type(e).__name__}")
            return
        done = time.perf_counter()
        if self.monitor is not None:
            self.monitor.sentence(res, (done - flushed) * 1000, reason)
        if self.release is not None and self.version is not None:
            self.release.observe_sentence(self.version.name, res, (done - flushed) * 1000, self.session_id)
        root.set({"compose.source": res.source, "compose.attempts": res.attempts,
                  "sentence.e2e_ms": round((done - flushed) * 1000, 2),
                  **({"output.value": res.translation.sentence_vi} if tel.capture_text else {})})
        if res.source == "fallback":
            root.error("câu dùng fallback")
        with self._open_lock:
            sid = self._next_sentence
            self._next_sentence += 1
            self._open[sid] = (root, flushed)
        self.sentences += 1
        pipe_attrs = self.pipeline_attrs()
        dropped_total = pipe_attrs["frames.dropped"]
        attrs = {
            **res.trace_attributes(),
            "sentence.end_reason": reason, "sentence.glosses": len(glosses),
            **pipe_attrs, "frames.dropped_since_last": dropped_total - self._dropped_at_last_sentence,
        }
        self._dropped_at_last_sentence = dropped_total
        self.trace.write("compose_sentence", attrs)
        t = res.translation
        self.emit({"type": "sentence", "sentence_vi": t.sentence_vi, "glosses": list(t.glosses),
                   "uncertain_glosses": list(t.uncertain_glosses), "confidence": t.confidence, "source": res.source,
                   "schema_valid": res.schema_valid, "attempts": res.attempts, "trace": attrs, "_sid": sid})

    def sentence_sent(self, sid: int, enq: float, send_start: float, send_end: float) -> None:
        """Máy chủ đã gửi xong câu: thêm span ws.send và kết thúc trace của câu."""
        with self._open_lock:
            item = self._open.pop(sid, None)
        if item is None:
            return
        root, _ = item
        self.telemetry.record("ws.send", root, enq, send_end, {"ws.message": "sentence"})
        root.set({"ws.sent": True})
        root.end(send_end)
