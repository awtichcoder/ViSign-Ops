"""Tracing OpenTelemetry cho pipeline live, xuất OTLP/HTTP tới Arize Phoenix CHẠY CỤC BỘ.

Cây span:

    frame                       (LẤY MẪU: 1 trace / TRACE_FRAME_SAMPLE_S giây mỗi phiên; frame chậm luôn được trace)
    ├─ frame.receive            backend nhận frame -> MediaPipe lấy ra khỏi ô chờ (độ dài 1)
    ├─ frame.decode_jpeg
    ├─ mediapipe
    ├─ keypoint.validate        cổng xác thực keypoint
    ├─ keypoint.normalize       chuẩn hóa + nội suy cửa sổ (chỉ frame có suy luận)
    ├─ recognize.model          mô hình nhận dạng (chỉ frame có suy luận)
    └─ ws.send                  chờ hàng gửi + gửi tin keypoints

    sentence                    (100%: mọi câu, mọi lần thử LLM, mọi fallback; không lấy mẫu)
    ├─ sentence.buffer          gom câu: gloss đầu tiên -> kết thúc câu
    ├─ compose                  ghép câu (single | cache | llm | fallback)
    │  ├─ llm.attempt           mỗi lần gọi LLM là một span (OpenInference kind=LLM, token, lỗi)
    │  └─ compose.fallback
    └─ ws.send                  gửi câu cho trình duyệt

Mọi span mang thuộc tính chung (`set_common`): llm_backend (mock/real), VALIDATION_LEVEL, cấu hình JPEG/độ phân giải.
Nhãn phiên bản (GĐ6: stable/canary, bộ mô hình + prompt + schema) gắn ở span gốc của phiên/câu/frame và được span con
thừa hưởng (`INHERITED_PREFIXES`), vì nhiều phiên bản chạy cùng lúc trong một tiến trình.

Lấy mẫu: chỉ span frame được lấy mẫu (ở ứng dụng, `FrameSampler`). Sampler của OpenTelemetry cố định ALWAYS_ON
(không đọc biến môi trường OTEL_TRACES_SAMPLER), hàng đợi xuất lớn (`EXPORT_QUEUE`), nên span câu/LLM/fallback
luôn được ghi 100%.

An toàn dữ liệu: mọi thuộc tính đi qua `sanitize()`:
- bỏ bytes / mảng numpy / dãy số dài (> MAX_NUMERIC_SEQ phần tử: hình dạng của keypoint) / dict lồng nhau;
- bỏ khóa có tên chỉ nội dung frame, keypoint hay bí mật (`FORBIDDEN_LEAVES`);
- chuỗi: che khóa API, giá trị header bí mật (redact) và bỏ hẳn nếu trông như ảnh JPEG/base64;
- endpoint chỉ được là loopback (Settings.otel_endpoint); không có Phoenix thì span vẫn tạo nhưng không đi đâu.
"""

from __future__ import annotations

import contextlib
import logging
import math
import re
import socket
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import numpy as np

from backend.config import Settings, redact

log = logging.getLogger(__name__)

# perf_counter (giây, đơn điệu) -> epoch ns cho OpenTelemetry
EPOCH_OFFSET_NS = time.time_ns() - time.perf_counter_ns()
MAX_STR = 4000
MAX_NUMERIC_SEQ = 32        # keypoint 1 khối tay = 21x3 = 63 số; giới hạn này chặn mọi khối keypoint
MAX_STR_SEQ = 32
EXPORT_QUEUE = 16384        # hàng đợi BatchSpanProcessor (mặc định 2048 có thể làm rơi span khi nhiều phiên)
INHERITED_PREFIXES = ("visign.version", "release.")   # span con chép các thuộc tính này từ span cha
FORBIDDEN_LEAVES = frozenset({
    "frame", "frames_data", "image", "img", "jpeg", "jpg", "pixels", "data", "bytes", "raw", "raw_frame",
    "keypoints", "landmarks", "pose", "face", "left_hand", "right_hand", "hands", "features",
    "api_key", "apikey", "authorization", "headers", "secret", "password", "cookie",
})
_JPEG_HINTS = ("/9j/", "\xff\xd8\xff", "data:image")


def to_ns(perf_s: float) -> int:
    return int(perf_s * 1e9) + EPOCH_OFFSET_NS


def _clean_value(v: Any, secrets: Sequence[str]) -> Any:
    """-> giá trị an toàn cho thuộc tính span, hoặc None nếu phải bỏ."""
    if v is None or isinstance(v, (bytes, bytearray, memoryview, np.ndarray, Mapping)):
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, str):
        if any(h in v for h in _JPEG_HINTS):
            return None
        v = redact(v, list(secrets))
        return v if len(v) <= MAX_STR else v[:MAX_STR] + "…"
    if isinstance(v, (list, tuple)):
        if not v:
            return None
        if all(isinstance(x, str) for x in v):
            items = [_clean_value(x, secrets) for x in v[:MAX_STR_SEQ]]
            return [x for x in items if x is not None] or None
        if all(isinstance(x, (int, float, np.generic)) and not isinstance(x, bool) for x in v):
            if len(v) > MAX_NUMERIC_SEQ:
                return None                     # dãy số dài: có thể là keypoint -> không bao giờ vào trace
            return [float(x) for x in v]
        return None
    return None


def sanitize(attrs: Mapping[str, Any] | None, secrets: Sequence[str] = ()) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in (attrs or {}).items():
        leaf = str(k).rsplit(".", 1)[-1].lower()
        if leaf in FORBIDDEN_LEAVES:
            continue
        cv = _clean_value(v, secrets)
        if cv is not None:
            out[str(k)] = cv
    return out


@dataclass
class FrameTimeline:
    """Mốc thời gian (time.perf_counter, giây) của một frame qua pipeline live. Chỉ có thời gian, không có nội dung."""

    ts_ms: int
    recv: float
    take: float
    decoded: float
    mp_done: float
    validate: tuple[float, float] | None = None
    features: tuple[float, float] | None = None
    model: tuple[float, float] | None = None
    enq: float | None = None
    send: tuple[float, float] | None = None
    valid: bool = True
    width: int = 0
    height: int = 0
    gloss: str | None = None
    confidence: float | None = None

    @property
    def end(self) -> float:
        return self.send[1] if self.send else (self.model or self.validate or (self.mp_done, self.mp_done))[1]

    @property
    def total_ms(self) -> float:
        return (self.end - self.recv) * 1000

    def stages_ms(self) -> dict[str, float]:
        """Thời gian từng bước (ms), cùng tên với backend/live/pipeline.py STAGES."""
        out = {"wait": self.take - self.recv, "decode": self.decoded - self.take, "mediapipe": self.mp_done - self.decoded}
        if self.validate:
            out["validate"] = self.validate[1] - self.validate[0]
        if self.features:
            out["features"] = self.features[1] - self.features[0]
        if self.model:
            out["model"] = self.model[1] - self.model[0]
        if self.enq is not None and self.send:
            out["ws_queue"] = self.send[0] - self.enq
            out["ws_send"] = self.send[1] - self.send[0]
        if self.send:
            out["backend_total"] = self.send[1] - self.recv
        return {k: max(0.0, v) * 1000 for k, v in out.items()}


class _NullSpan:
    """Span rỗng khi tắt tracing (cùng giao diện với SpanHandle)."""

    span = None

    def set(self, attrs: Mapping[str, Any] | None) -> None: ...
    def error(self, message: str) -> None: ...
    def end(self, end_perf: float | None = None) -> None: ...


@dataclass
class SpanHandle:
    span: Any
    secrets: Sequence[str]

    def set(self, attrs: Mapping[str, Any] | None) -> None:
        if attrs:
            self.span.set_attributes(sanitize(attrs, self.secrets))

    def error(self, message: str) -> None:
        from opentelemetry.trace import Status, StatusCode

        self.span.set_status(Status(StatusCode.ERROR, redact(message, list(self.secrets))[:300]))

    def end(self, end_perf: float | None = None) -> None:
        self.span.end(end_time=to_ns(end_perf) if end_perf is not None else None)


@dataclass
class Telemetry:
    """Lớp bọc OpenTelemetry. enabled=False (hoặc thiếu opentelemetry-sdk) -> mọi lời gọi là no-op."""

    settings: Settings | None = None
    exporters: list[Any] = field(default_factory=list)     # SpanExporter thêm (test dùng InMemorySpanExporter)
    enabled: bool = True
    otlp: bool = False                                     # gửi OTLP tới Phoenix (settings.otel_endpoint)
    sample_s: float = 1.0                                  # 1 trace frame / sample_s giây mỗi phiên (0 = không)
    slow_frame_ms: float = 1500.0
    capture_text: bool = True

    def __post_init__(self) -> None:
        self.secrets: list[str] = self.settings.secrets if self.settings else []
        self.common: dict[str, Any] = {}
        self._lock = threading.Lock()
        self._provider: Any = None
        self._tracer: Any = None
        self._phoenix_checked = 0.0
        self._phoenix_up = False
        if not self.enabled:
            return
        try:
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
        except ImportError:                       # chưa cài opentelemetry-sdk: chạy không trace
            log.warning("chưa cài opentelemetry-sdk: tắt tracing")
            self.enabled = False
            return
        project = self.settings.otel_project if self.settings else "visign-live"
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        # sampler cố định: không để OTEL_TRACES_SAMPLER (biến môi trường) làm mất span câu/LLM
        self._provider = TracerProvider(sampler=ALWAYS_ON, resource=Resource.create({
            "service.name": "visign-live", "openinference.project.name": project}))
        self._provider.add_span_processor(_CommonAttributes(self))
        for exp in self.exporters:
            self._provider.add_span_processor(SimpleSpanProcessor(exp))
        if self.otlp and self.settings is not None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            # Phoenix chưa chạy: exporter chỉ ghi lỗi ở mức ERROR, pipeline không bị ảnh hưởng (luồng riêng)
            for name in ("opentelemetry.exporter.otlp.proto.http.trace_exporter", "opentelemetry.sdk.trace.export"):
                logging.getLogger(name).setLevel(logging.CRITICAL)
            self._provider.add_span_processor(BatchSpanProcessor(
                OTLPSpanExporter(endpoint=self.settings.otel_endpoint, timeout=2), export_timeout_millis=2000,
                max_queue_size=EXPORT_QUEUE))
        self._tracer = self._provider.get_tracer("visign")

    @classmethod
    def from_settings(cls, s: Settings) -> "Telemetry":
        return cls(settings=s, enabled=s.tracing_enabled, otlp=s.tracing_enabled,
                   sample_s=s.trace_frame_sample_s, capture_text=s.trace_capture_text)

    # ---- thuộc tính chung ---------------------------------------------------------------------------
    def set_common(self, attrs: Mapping[str, Any]) -> None:
        self.common = sanitize(attrs, self.secrets)

    # ---- span trực tiếp (ghép câu: chạy tuần tự trên một luồng) ------------------------------------------
    @contextlib.contextmanager
    def span(self, name: str, attrs: Mapping[str, Any] | None = None) -> Iterator[SpanHandle | _NullSpan]:
        if not self.enabled:
            yield _NullSpan()
            return
        with self._tracer.start_as_current_span(name, attributes=sanitize(attrs, self.secrets),
                                                record_exception=False, set_status_on_exception=True) as sp:
            yield SpanHandle(sp, self.secrets)

    def start_root(self, name: str, start_perf: float | None = None,
                   attrs: Mapping[str, Any] | None = None) -> SpanHandle | _NullSpan:
        """Span gốc (trace mới), kết thúc bằng .end(); dùng `use()` để span con trong ngữ cảnh của nó."""
        if not self.enabled:
            return _NullSpan()
        from opentelemetry.context import Context

        sp = self._tracer.start_span(name, context=Context(), attributes=sanitize(attrs, self.secrets),
                                     start_time=to_ns(start_perf) if start_perf is not None else None)
        return SpanHandle(sp, self.secrets)

    @contextlib.contextmanager
    def use(self, parent: SpanHandle | _NullSpan) -> Iterator[None]:
        if not self.enabled or parent.span is None:
            yield
            return
        from opentelemetry import trace

        with trace.use_span(parent.span, end_on_exit=False):
            yield

    def record(self, name: str, parent: SpanHandle | _NullSpan, start_perf: float, end_perf: float,
               attrs: Mapping[str, Any] | None = None, error: str | None = None) -> None:
        """Span con đã xong (mốc thời gian đo trước), ví dụ các bước của frame đo ở luồng MediaPipe."""
        if not self.enabled or parent.span is None:
            return
        from opentelemetry import trace

        ctx = trace.set_span_in_context(parent.span)
        sp = self._tracer.start_span(name, context=ctx, attributes=sanitize(attrs, self.secrets),
                                     start_time=to_ns(start_perf))
        h = SpanHandle(sp, self.secrets)
        if error:
            h.error(error)
        h.end(max(end_perf, start_perf))

    # ---- trace của một frame (dựng lại từ FrameTimeline sau khi gửi xong) ------------------------------
    def frame_sampler(self) -> "FrameSampler":
        """Bộ lấy mẫu frame cho MỘT phiên (mỗi phiên tối đa 1 trace frame / sample_s giây + frame chậm)."""
        return FrameSampler(self.sample_s if self.enabled else 0.0, self.slow_frame_ms, enabled=self.enabled)

    def frame_trace(self, tl: FrameTimeline, attrs: Mapping[str, Any] | None = None) -> None:
        if not self.enabled:
            return
        root = self.start_root("frame", tl.recv, {
            "openinference.span.kind": "CHAIN", "frame.ts_ms": tl.ts_ms, "frame.valid": tl.valid,
            "frame.width": tl.width, "frame.height": tl.height, "frame.total_ms": round(tl.total_ms, 2),
            **{f"stage.{k}.ms": round(v, 2) for k, v in tl.stages_ms().items()},
            **({"gloss.emitted": tl.gloss, "gloss.confidence": tl.confidence}
               if tl.gloss is not None and self.capture_text else {}),
            **(attrs or {})})
        self.record("frame.receive", root, tl.recv, tl.take)
        self.record("frame.decode_jpeg", root, tl.take, tl.decoded)
        self.record("mediapipe", root, tl.decoded, tl.mp_done)
        if tl.validate:
            self.record("keypoint.validate", root, *tl.validate, attrs={"keypoint.valid": tl.valid})
        if tl.features:
            self.record("keypoint.normalize", root, *tl.features)
        if tl.model:
            self.record("recognize.model", root, *tl.model,
                        attrs={"gloss.emitted": tl.gloss} if tl.gloss is not None and self.capture_text else None)
        if tl.send:
            self.record("ws.send", root, tl.enq if tl.enq is not None else tl.send[0], tl.send[1],
                        attrs={"ws.message": "keypoints"})
        root.end(tl.end)

    # ---- Phoenix -----------------------------------------------------------------------------------
    def phoenix_up(self, every_s: float = 10.0) -> bool:
        """Kiểm tra (có nhớ đệm) Phoenix có đang nghe ở endpoint không: chỉ để hiển thị trên dashboard."""
        if not (self.enabled and self.otlp and self.settings):
            return False
        now = time.monotonic()
        if now - self._phoenix_checked >= every_s:
            self._phoenix_checked = now
            u = urlparse(self.settings.otel_endpoint)
            try:
                with socket.create_connection((u.hostname or "127.0.0.1", u.port or 80), timeout=0.2):
                    self._phoenix_up = True
            except OSError:
                self._phoenix_up = False
        return self._phoenix_up

    def flush(self) -> None:
        if self._provider is not None:
            self._provider.force_flush(2000)

    def shutdown(self) -> None:
        if self._provider is not None:
            self._provider.shutdown()


class FrameSampler:
    """Lấy mẫu span frame theo thời gian (theo mốc nhận frame), riêng cho từng phiên."""

    def __init__(self, interval_s: float, slow_ms: float = 1500.0, enabled: bool = True) -> None:
        self.interval_s, self.slow_ms, self.enabled = interval_s, slow_ms, enabled
        self._last: float | None = None
        self._lock = threading.Lock()

    def take(self, tl: FrameTimeline) -> bool:
        if not self.enabled:
            return False
        if tl.total_ms > self.slow_ms:
            return True
        if self.interval_s <= 0:
            return False
        with self._lock:
            if self._last is None or tl.recv - self._last >= self.interval_s:
                self._last = tl.recv
                return True
        return False


class _CommonAttributes:
    """SpanProcessor: gắn thuộc tính chung (phiên bản, llm_backend, VALIDATION_LEVEL, cấu hình frame) vào MỌI span."""

    def __init__(self, tel: Telemetry) -> None:
        self.tel = tel

    def on_start(self, span: Any, parent_context: Any = None) -> None:
        if self.tel.common:
            span.set_attributes(self.tel.common)
        from opentelemetry import trace

        # parent_context=None: cha là span hiện tại của luồng (start_as_current_span lồng nhau)
        parent = trace.get_current_span(parent_context)
        attrs = getattr(parent, "attributes", None)        # span SDK còn mở: đọc được thuộc tính
        if attrs:
            own = span.attributes or {}
            span.set_attributes({k: v for k, v in attrs.items() if k.startswith(INHERITED_PREFIXES) and k not in own})

    def on_end(self, span: Any) -> None: ...
    def shutdown(self) -> None: ...
    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True

    def _on_ending(self, span: Any) -> None: ...


NOOP = Telemetry(enabled=False)

_FMT_RE = re.compile(r"\s+")


def one_line(text: str, limit: int = 600) -> str:
    """Rút gọn văn bản nhiều dòng cho thuộc tính span."""
    t = _FMT_RE.sub(" ", text).strip()
    return t if len(t) <= limit else t[:limit] + "…"
