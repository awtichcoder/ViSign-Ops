"""Logic thu MỘT mẫu (không phụ thuộc giao diện/webcam => kiểm thử được).

Mỗi frame: RawParts -> KeypointValidator (chuẩn hóa + Pydantic) -> ghi nhận.
Quay đủ THỜI LƯỢNG cửa sổ (window.WINDOW_MS) chứ không đếm frame, vì FPS webcam dao động.
Mẫu lưu ở FPS gốc kèm timestamp; huấn luyện/nhận dạng nội suy về WINDOW_FRAMES frame
(window.resample_sequence). Xong -> kiểm tra chất lượng -> chấp nhận hoặc yêu cầu quay lại.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.keypoints.normalize import RawParts, join_raw
from backend.keypoints.validator import KeypointValidator
from backend.keypoints.window import WINDOW_MS


@dataclass(frozen=True)
class QualityConfig:
    min_valid_ratio: float = 0.9  # >= 90% frame qua được KeypointFrame
    # >= 40% frame thấy ít nhất 1 tay. Cửa sổ 2.67 s gồm cả tư thế nghỉ trước/sau; từ ngắn nhất
    # (~1.3 s) chỉ chiếm ~49% cửa sổ, nên ngưỡng cũ 60% (của cửa sổ 1 s) sẽ loại oan.
    min_hand_ratio: float = 0.4
    min_fps: float = 10.0         # dưới mức này chuyển động bị "giật", dữ liệu kém


@dataclass
class SampleResult:
    raw: np.ndarray                  # (T, 1605)
    timestamps_ms: list[int]
    valid_frames: list[bool]
    hands_detected: list[int]
    fps: float
    accepted: bool
    problems: list[str] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return len(self.timestamps_ms)

    @property
    def valid_ratio(self) -> float:
        return sum(self.valid_frames) / self.n_frames if self.n_frames else 0.0

    @property
    def hand_ratio(self) -> float:
        return sum(h > 0 for h in self.hands_detected) / self.n_frames if self.n_frames else 0.0


class SampleRecorder:
    def __init__(
        self,
        duration_ms: int = WINDOW_MS,
        validator: KeypointValidator | None = None,
        quality: QualityConfig = QualityConfig(),
    ) -> None:
        if duration_ms <= 0:
            raise ValueError("duration_ms phải > 0")
        self.duration_ms = duration_ms
        self.validator = validator or KeypointValidator()
        self.quality = quality
        self.reset()

    def reset(self) -> None:
        self._raw: list[np.ndarray] = []
        self._ts: list[int] = []
        self._valid: list[bool] = []
        self._hands: list[int] = []

    @property
    def count(self) -> int:
        return len(self._raw)

    @property
    def elapsed_ms(self) -> int:
        return self._ts[-1] - self._ts[0] if self._ts else 0

    @property
    def done(self) -> bool:
        return self.elapsed_ms >= self.duration_ms

    def add(self, parts: RawParts, timestamp_ms: int, aspect: float) -> bool:
        """Thêm 1 frame. Trả True khi đoạn đã quay phủ đủ duration_ms (frame cuối ở mốc ≥ duration)."""
        if self.done:
            return True
        if self._ts and timestamp_ms <= self._ts[-1]:
            raise ValueError("timestamp phải tăng dần")
        frame = self.validator.check(parts, timestamp_ms, aspect)
        self._raw.append(join_raw(parts))
        self._ts.append(int(timestamp_ms))
        self._valid.append(frame is not None)
        self._hands.append((parts.left_hand is not None) + (parts.right_hand is not None))
        return self.done

    def finish(self) -> SampleResult:
        if not self.done:
            raise RuntimeError(f"mới quay {self.elapsed_ms}/{self.duration_ms} ms")
        n = self.count
        fps = (n - 1) / (self.elapsed_ms / 1000.0)
        q = self.quality
        valid_ratio = sum(self._valid) / n
        hand_ratio = sum(h > 0 for h in self._hands) / n
        problems = []
        if valid_ratio < q.min_valid_ratio:
            problems.append(f"chỉ {valid_ratio:.0%} frame hợp lệ (cần ≥ {q.min_valid_ratio:.0%}) — ngồi gọn trong khung, đủ sáng")
        if hand_ratio < q.min_hand_ratio:
            problems.append(f"chỉ {hand_ratio:.0%} frame thấy tay (cần ≥ {q.min_hand_ratio:.0%}) — đưa tay vào khung")
        if fps < q.min_fps:
            problems.append(f"FPS thấp {fps:.1f} (cần ≥ {q.min_fps}) — đóng bớt ứng dụng, giảm độ phân giải")
        result = SampleResult(
            raw=np.stack(self._raw).astype(np.float32),
            timestamps_ms=list(self._ts),
            valid_frames=list(self._valid),
            hands_detected=list(self._hands),
            fps=fps,
            accepted=not problems,
            problems=problems,
        )
        self.reset()
        return result
