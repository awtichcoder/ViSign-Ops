"""Pipeline keypoint live: frame JPEG -> MediaPipe ở luồng riêng, KHÔNG dồn frame.

- `LatestSlot`: hàng đợi độ dài 1. Frame mới đến khi frame trước chưa được xử lý thì frame trước bị bỏ (đếm vào
  `dropped`). MediaPipe luôn xử lý frame MỚI NHẤT, nên độ trễ không tăng dần khi máy chậm.
- `KeypointPipeline`: luồng riêng giải mã JPEG và chạy HolisticLandmarker, gọi `on_result` cho mỗi frame xong.
  Dùng chung cho máy chủ live (backend/live/server.py) và script quay dữ liệu (data_collection/record.py), để dữ liệu
  huấn luyện đi qua đúng pipeline lúc chạy thật (cùng JPEG, cùng FPS).
- Frame chỉ nằm trong bộ nhớ: không ghi đĩa, không ghi log nội dung (lỗi giải mã chỉ ghi số byte).
- Thời gian từng bước (`STAGES`) được đo cho mỗi frame và đưa vào số liệu/trace dưới dạng p50/p95.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from backend.keypoints.normalize import RawParts
from backend.live.frames import decode_jpeg


class Extractor(Protocol):
    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> RawParts: ...
    def close(self) -> None: ...


@dataclass
class FrameIn:
    data: bytes          # JPEG
    ts_ms: int           # mốc thời gian phía client (tăng dần)
    recv: float          # time.perf_counter() lúc backend nhận


@dataclass
class FrameResult:
    parts: RawParts
    ts_ms: int
    width: int
    height: int
    decode_ms: float
    mediapipe_ms: float
    wait_ms: float               # thời gian nằm trong ô chờ trước khi được xử lý
    recv: float = 0.0            # time.perf_counter() lúc backend nhận frame (đo tổng thời gian tới lúc gửi xong)
    frame: np.ndarray | None = None   # chỉ khi keep_frame=True (script quay hiển thị lại); không bao giờ ghi ra đĩa
    marks: tuple[float, float, float] = (0.0, 0.0, 0.0)   # perf_counter: lấy khỏi ô chờ, giải mã xong, MediaPipe xong


class LatestSlot:
    """Hàng đợi độ dài 1: put() thay frame cũ chưa xử lý (đếm dropped)."""

    def __init__(self) -> None:
        self._item: FrameIn | None = None
        self._cv = threading.Condition()
        self.closed = False
        self.dropped = 0

    def put(self, item: FrameIn) -> bool:
        """-> True nếu đã bỏ một frame cũ."""
        with self._cv:
            replaced = self._item is not None
            if replaced:
                self.dropped += 1
            self._item = item
            self._cv.notify()
            return replaced

    def take(self, timeout: float | None = None) -> FrameIn | None:
        with self._cv:
            if self._item is None and not self.closed:
                self._cv.wait(timeout)
            item, self._item = self._item, None
            return item

    def close(self) -> None:
        with self._cv:
            self.closed = True
            self._cv.notify_all()


# Các bước của pipeline live, theo thứ tự một frame đi qua (ms mỗi frame):
STAGES = {
    "wait": "chờ trong ô (độ dài 1)",
    "decode": "giải mã JPEG",
    "mediapipe": "MediaPipe Holistic",
    "validate": "cổng xác thực keypoint",
    "features": "chuẩn hóa + nội suy cửa sổ 80 frame (chỉ frame có suy luận)",
    "model": "mô hình nhận dạng (chỉ frame có suy luận)",
    "ws_queue": "chờ trong hàng gửi WebSocket",
    "ws_send": "gửi WebSocket (tin keypoints)",
    "backend_total": "backend nhận frame -> gửi xong tin keypoints",
}


def _pct(xs: list[float], q: float) -> float:
    return round(xs[min(len(xs) - 1, int(q * (len(xs) - 1)))], 2) if xs else 0.0


@dataclass
class PipelineStats:
    received: int = 0
    processed: int = 0
    decode_errors: int = 0
    window_s: float = 2.67           # FPS tính trên cửa sổ bằng cửa sổ nhận dạng
    _recv_times: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    _done_times: deque[float] = field(default_factory=lambda: deque(maxlen=600))
    _mp_ms: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    _wait_ms: deque[float] = field(default_factory=lambda: deque(maxlen=200))
    _stages: dict[str, deque[float]] = field(default_factory=dict)

    def record(self, stage: str, ms: float) -> None:
        """Ghi thời gian một bước (gọi được từ nhiều luồng: deque.append là nguyên tử)."""
        q = self._stages.get(stage)
        if q is None:
            q = self._stages.setdefault(stage, deque(maxlen=200))
        q.append(ms)

    def stage_summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for name in STAGES:
            xs = sorted(self._stages.get(name, ()))
            if xs:
                out[name] = {"p50": _pct(xs, 0.5), "p95": _pct(xs, 0.95), "n": len(xs)}
        return out

    @staticmethod
    def _rate(times: deque[float], now: float, window: float) -> float:
        recent = [t for t in times if now - t <= window]
        if len(recent) < 2:
            return 0.0
        return (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6)

    def snapshot(self, dropped: int) -> dict[str, Any]:
        now = time.perf_counter()
        mp = sorted(self._mp_ms)
        wait = sorted(self._wait_ms)
        p = _pct
        return {
            "frames_received": self.received, "frames_processed": self.processed, "frames_dropped": dropped,
            "decode_errors": self.decode_errors,
            "fps_in": round(self._rate(self._recv_times, now, self.window_s), 1),
            "fps_processed": round(self._rate(self._done_times, now, self.window_s), 1),
            "mediapipe_ms_p50": p(mp, 0.5), "mediapipe_ms_p95": p(mp, 0.95),
            "wait_ms_p50": p(wait, 0.5), "stages_ms": self.stage_summary(),
        }


class KeypointPipeline:
    def __init__(self, on_result: Callable[[FrameResult], None],
                 extractor_factory: Callable[[], Extractor] | None = None, keep_frame: bool = False,
                 on_error: Callable[[str], None] | None = None) -> None:
        self.on_result = on_result
        self.on_error = on_error
        self.extractor_factory = extractor_factory
        self.keep_frame = keep_frame
        self.slot = LatestSlot()
        self.stats = PipelineStats()
        self._last_ts = -1
        self._thread = threading.Thread(target=self._run, name="mediapipe-worker", daemon=True)
        self._ready = threading.Event()
        self._error: BaseException | None = None

    # ---- phía nhận frame (luồng WebSocket / camera) ---------------------------------------------
    def start(self, timeout: float = 60.0) -> "KeypointPipeline":
        self._thread.start()
        self._ready.wait(timeout)          # đợi tạo xong landmarker (model ~13 MB)
        if self._error is not None:
            raise RuntimeError(f"không khởi động được MediaPipe: {self._error}")
        return self

    def submit(self, data: bytes, ts_ms: int) -> bool:
        """Đưa frame JPEG vào ô chờ. -> True nếu frame trước đó bị bỏ."""
        self.stats.received += 1
        now = time.perf_counter()
        self.stats._recv_times.append(now)
        return self.slot.put(FrameIn(data, int(ts_ms), now))

    def snapshot(self) -> dict[str, Any]:
        return self.stats.snapshot(self.slot.dropped)

    def stop(self, timeout: float = 5.0) -> None:
        self.slot.close()
        if self._thread.is_alive():
            self._thread.join(timeout)

    # ---- luồng MediaPipe ------------------------------------------------------------------------
    def _make_extractor(self) -> Extractor:
        if self.extractor_factory is not None:
            return self.extractor_factory()
        from data_collection.extractor import HolisticExtractor

        return HolisticExtractor()

    def _run(self) -> None:
        try:
            ex = self._make_extractor()
        except BaseException as e:  # noqa: BLE001
            self._error = e
            self._ready.set()
            return
        self._ready.set()
        try:
            while not self.slot.closed:
                item = self.slot.take(timeout=0.5)
                if item is None:
                    continue
                t0 = time.perf_counter()
                try:
                    bgr = decode_jpeg(item.data)
                except ValueError as e:
                    self.stats.decode_errors += 1
                    if self.on_error:
                        self.on_error(str(e))          # chỉ số byte, không có nội dung frame
                    continue
                t1 = time.perf_counter()
                ts = max(item.ts_ms, self._last_ts + 1)     # MediaPipe yêu cầu mốc tăng nghiêm ngặt
                self._last_ts = ts
                parts = ex.process(bgr, ts)
                t2 = time.perf_counter()
                self.stats.processed += 1
                self.stats._done_times.append(time.perf_counter())
                mp_ms = (t2 - t1) * 1000
                wait_ms = (t0 - item.recv) * 1000 if item.recv else 0.0
                self.stats._mp_ms.append(mp_ms)
                self.stats._wait_ms.append(wait_ms)
                self.stats.record("wait", wait_ms)
                self.stats.record("decode", (t1 - t0) * 1000)
                self.stats.record("mediapipe", mp_ms)
                h, w = bgr.shape[:2]
                res = FrameResult(parts, ts, w, h, (t1 - t0) * 1000, mp_ms, wait_ms, item.recv,
                                  bgr if self.keep_frame else None, (t0, t1, t2))
                del bgr
                try:
                    self.on_result(res)
                except Exception as e:  # noqa: BLE001
                    if self.on_error:
                        self.on_error(f"lỗi xử lý kết quả: {type(e).__name__}: {e}")
        finally:
            ex.close()
