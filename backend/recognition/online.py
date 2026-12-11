"""Nhận dạng trên luồng: cửa sổ trượt 80 frame (2.67 s), suy luận mỗi `stride_ms`.

Quy tắc phát gloss (StabilityGate):
1. Lớp có xác suất cao nhất là BLANK, hoặc xác suất < threshold: không phát, xóa chuỗi ổn định.
   Riêng BLANK còn mở khóa: sau đó lại được phát cùng gloss vừa phát (người ký ký lại từ đó).
2. Cùng một gloss thắng ở N cửa sổ liên tiếp (n_stable): phát.
3. Chấp nhận sớm: xác suất ≥ early_threshold thì phát ngay, không chờ đủ N.
4. Không phát lại gloss vừa phát khi chưa gặp BLANK. Một lần ký kéo dài qua nhiều cửa sổ
   chỉ cho ra một gloss.
"""

from __future__ import annotations

import time
from collections import deque

import numpy as np

from backend.keypoints.normalize import RawParts, join_raw
from backend.keypoints.window import WINDOW_MS
from backend.recognition.bundle import Predictor, StreamParams
from backend.recognition.features import window_features
from backend.recognition.validator import GlossValidator
from backend.schemas.gloss import GlossPrediction

DEFAULT_STREAM = StreamParams(stride_ms=167, n_stable=2, threshold=0.6, early_threshold=0.9)
WARMUP_MS = WINDOW_MS // 2   # chưa suy luận khi đệm còn quá ngắn


class StabilityGate:
    """Logic quyết định thuần (không gọi mô hình): tái dùng khi dò tham số trên xác suất có sẵn."""

    def __init__(self, params: StreamParams, blank_index: int) -> None:
        self.params = params
        self.blank_index = blank_index
        self.reset()

    def reset(self) -> None:
        self._label: int | None = None
        self._probs: list[float] = []
        self._last_emitted: int | None = None

    def update(self, probs: np.ndarray) -> tuple[int, float] | None:
        """Một cửa sổ mới -> (chỉ số lớp, độ tin cậy) nếu phát gloss, ngược lại None."""
        k = int(np.argmax(probs))
        p = float(probs[k])
        if k == self.blank_index or p < self.params.threshold:
            self._label, self._probs = None, []
            if k == self.blank_index:
                self._last_emitted = None
            return None
        if k == self._label:
            self._probs.append(p)
        else:
            self._label, self._probs = k, [p]
        if k == self._last_emitted:
            return None
        early = self.params.early_threshold is not None and p >= self.params.early_threshold
        if len(self._probs) >= self.params.n_stable or early:
            self._last_emitted = k
            return k, float(np.mean(self._probs[-self.params.n_stable:]))
        return None


class OnlineRecognizer:
    def __init__(
        self,
        predictor: Predictor,
        params: StreamParams | None = None,
        validator: GlossValidator | None = None,
        aspect: float = 4 / 3,
    ) -> None:
        self.predictor = predictor
        self.params = params or predictor.config.stream or DEFAULT_STREAM
        self.validator = validator or GlossValidator()
        self.aspect = aspect
        self.gate = StabilityGate(self.params, predictor.blank_index)
        self.last_probs: np.ndarray | None = None
        self.window_log: list[tuple[int, np.ndarray]] | None = None   # bật để ghi (t, xác suất) mỗi cửa sổ
        self.last_timing: dict[str, float] | None = None   # ms của lần suy luận gần nhất: features, model
        self.last_marks: tuple[float, float, float] | None = None
        self.reset()

    def reset(self) -> None:
        self._buf: deque[tuple[int, np.ndarray]] = deque()
        self._last_infer: int | None = None
        self.gate.reset()

    def push_parts(self, parts: RawParts, timestamp_ms: int) -> GlossPrediction | None:
        return self.push(join_raw(parts), timestamp_ms)

    def push(self, raw_frame: np.ndarray, timestamp_ms: int) -> GlossPrediction | None:
        """Thêm 1 frame RAW (1605,). Trả GlossPrediction khi phát gloss (đã qua cổng xác thực)."""
        now = int(timestamp_ms)
        if self._buf and now <= self._buf[-1][0]:
            raise ValueError("timestamp phải tăng dần")
        self._buf.append((now, np.asarray(raw_frame, dtype=np.float32)))
        while len(self._buf) > 2 and self._buf[1][0] <= now - WINDOW_MS:
            self._buf.popleft()   # giữ đúng 1 frame trước mốc đầu cửa sổ để nội suy
        if now - self._buf[0][0] < WARMUP_MS:
            return None
        if self._last_infer is not None and now - self._last_infer < self.params.stride_ms:
            return None
        self._last_infer = now

        t0 = time.perf_counter()
        ts = np.array([t for t, _ in self._buf])
        raw = np.stack([f for _, f in self._buf])
        feats = window_features(raw, ts, self.aspect, span_ms=(now - WINDOW_MS, now))
        t1 = time.perf_counter()
        self.last_probs = self.predictor.predict_proba(feats)[0]
        t2 = time.perf_counter()
        self.last_timing = {"features": (t1 - t0) * 1000, "model": (t2 - t1) * 1000}
        self.last_marks = (t0, t1, t2)      # mốc perf_counter cho span keypoint.normalize / recognize.model (GĐ5)
        if self.window_log is not None:
            self.window_log.append((now, self.last_probs))
        decision = self.gate.update(self.last_probs)
        if decision is None:
            return None
        k, conf = decision
        return self.validator.check({
            "gloss": self.predictor.labels[k],
            "confidence": conf,
            "window_start_ms": max(0, now - WINDOW_MS),
            "window_end_ms": now,
        })
