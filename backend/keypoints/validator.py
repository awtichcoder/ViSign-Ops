"""Cổng xác thực đầu ra Công cụ 1: frame hợp lệ đi tiếp, frame lỗi bị loại + ghi log.

`enabled=False` tắt xác thực (dựng KeypointFrame bằng model_construct, không kiểm tra)
— dùng cho Thí nghiệm B (RQ2): so sánh pipeline có/không xác thực đầu ra công cụ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from pydantic import ValidationError

from backend.keypoints.normalize import FrameRejected, RawParts, build_keypoint_frame, normalize_frame
from backend.schemas.keypoint import KeypointFrame
from backend.validation_log import ValidationLogger


@dataclass
class FrameStats:
    total: int = 0
    accepted: int = 0
    rejected_by_reason: dict[str, int] = field(default_factory=dict)

    @property
    def rejected(self) -> int:
        return self.total - self.accepted

    @property
    def reject_rate(self) -> float:
        return self.rejected / self.total if self.total else 0.0


def _summary(parts: RawParts) -> dict[str, object]:
    """Tóm tắt frame để ghi log: KHÔNG ghi toàn bộ toạ độ (dung lượng + riêng tư)."""
    out: dict[str, object] = {
        "has_pose": parts.pose is not None,
        "has_face": parts.face is not None,
        "has_left": parts.left_hand is not None,
        "has_right": parts.right_hand is not None,
    }
    if parts.pose is not None and len(parts.pose) > 12:
        out["shoulders_xy"] = np.round(parts.pose[[11, 12], :2], 4).tolist()
    return out


class KeypointValidator:
    def __init__(self, logger: ValidationLogger | None = None, enabled: bool = True) -> None:
        self.logger = logger
        self.enabled = enabled
        self.stats = FrameStats()

    def check(self, parts: RawParts, timestamp_ms: int, aspect: float = 1.0) -> KeypointFrame | None:
        """Trả KeypointFrame hợp lệ, hoặc None (đã ghi log lý do)."""
        self.stats.total += 1
        try:
            frame = build_keypoint_frame(parts, timestamp_ms, aspect) if self.enabled \
                else self._build_unchecked(parts, timestamp_ms, aspect)
        except FrameRejected as e:
            self._reject(e.error_type, parts, lambda lg: lg.log(e.error_type, e.field, e.message, _summary(parts)))
            return None
        except ValidationError as e:
            first = e.errors(include_url=False)[0]["type"] if e.errors() else "validation_error"
            self._reject(first, parts, lambda lg: lg.log_validation_error(e, _summary(parts)))
            return None
        self.stats.accepted += 1
        return frame

    # ---- nội bộ -------------------------------------------------------------
    def _reject(self, reason: str, parts: RawParts, write) -> None:  # noqa: ANN001
        self.stats.rejected_by_reason[reason] = self.stats.rejected_by_reason.get(reason, 0) + 1
        if self.logger is not None:
            write(self.logger)

    @staticmethod
    def _build_unchecked(parts: RawParts, timestamp_ms: int, aspect: float) -> KeypointFrame:
        """Chế độ TẮT xác thực: vẫn chuẩn hóa nhưng bỏ qua mọi kiểm tra schema.

        Frame lỗi (không có người, NaN, vượt giới hạn) đi tiếp NGUYÊN TRẠNG,
        không bị "làm sạch" — đúng mục đích của Thí nghiệm B.
        """
        return KeypointFrame.model_construct(**normalize_frame(parts, timestamp_ms, aspect, strict=False))
