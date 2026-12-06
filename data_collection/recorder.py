"""Logic thu MỘT mẫu (không phụ thuộc giao diện/webcam => kiểm thử được).

Mỗi frame: RawParts -> KeypointValidator (chuẩn hóa + Pydantic) -> ghi nhận.
Đủ N frame -> kiểm tra chất lượng cả mẫu -> chấp nhận hoặc yêu cầu quay lại.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.keypoints.normalize import RawParts, join_raw
from backend.keypoints.validator import KeypointValidator


@dataclass(frozen=True)
class QualityConfig:
    min_valid_ratio: float = 0.9  # >= 90% frame qua được KeypointFrame
    min_hand_ratio: float = 0.6   # >= 60% frame thấy ít nhất 1 tay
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


class SampleRecorder:
    def __init__(
        self,
        n_frames: int = 30,
        validator: KeypointValidator | None = None,
        quality: QualityConfig = QualityConfig(),
    ) -> None:
        if n_frames <= 0:
            raise ValueError("n_frames phải > 0")
        self.n_frames = n_frames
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
    def done(self) -> bool:
        return self.count >= self.n_frames

    def add(self, parts: RawParts, timestamp_ms: int, aspect: float) -> bool:
        """Thêm 1 frame. Trả True khi đã đủ n_frames."""
        if self.done:
            return True
        frame = self.validator.check(parts, timestamp_ms, aspect)
        self._raw.append(join_raw(parts))
        self._ts.append(int(timestamp_ms))
        self._valid.append(frame is not None)
        self._hands.append((parts.left_hand is not None) + (parts.right_hand is not None))
        return self.done

    def finish(self) -> SampleResult:
        if not self.done:
            raise RuntimeError(f"mới có {self.count}/{self.n_frames} frame")
        span = (self._ts[-1] - self._ts[0]) / 1000.0
        fps = (self.n_frames - 1) / span if span > 0 else 0.0
        q = self.quality
        valid_ratio = sum(self._valid) / self.n_frames
        hand_ratio = sum(h > 0 for h in self._hands) / self.n_frames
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
