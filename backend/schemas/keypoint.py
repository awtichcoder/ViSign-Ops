"""Schema đầu ra của Công cụ 1 (thu nhận keypoint).

Mọi frame đi vào mô hình nhận dạng PHẢI là một KeypointFrame hợp lệ.
Frame không hợp lệ bị loại và ghi log lý do (xem backend/keypoints/validator.py).

Toạ độ trong schema là toạ độ ĐÃ CHUẨN HÓA (gốc = trung điểm vai,
đơn vị = độ rộng vai), không phải toạ độ ảnh thô.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.keypoints.layout import COORD_LIMIT, FACE_DIM, HAND_DIM, POSE_DIM

# strict=True: không chấp nhận chuỗi "0.5" hay bool; allow_inf_nan=False: chặn NaN/Inf.
Coord = Annotated[float, Field(strict=True, allow_inf_nan=False)]


def _check_vector(values: list[float], expected_len: int, name: str) -> list[float]:
    if len(values) != expected_len:
        raise ValueError(f"{name}: cần {expected_len} giá trị, nhận {len(values)}")
    worst = max((abs(v) for v in values), default=0.0)
    if worst > COORD_LIMIT:
        raise ValueError(
            f"{name}: toạ độ {worst:.2f} vượt giới hạn ±{COORD_LIMIT} (đơn vị độ rộng vai)"
        )
    return values


class KeypointFrame(BaseModel):
    """Một frame keypoint đã chuẩn hóa.

    - left_hand / right_hand: 21 điểm x 3 = 63 giá trị, hoặc None nếu không thấy tay.
    - pose: 25 điểm thân trên x 3 = 75 giá trị (bắt buộc: cần vai để chuẩn hóa).
    - face: 31 điểm mặt rút gọn x 3 = 93 giá trị, hoặc None.
      (Bổ sung so với đặc tả ban đầu vì kiến trúc có dùng mặt rút gọn.)
    - hands_detected: 0, 1 hoặc 2 — phải khớp số tay khác None.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    timestamp_ms: int = Field(strict=True, ge=0)
    left_hand: list[Coord] | None
    right_hand: list[Coord] | None
    pose: list[Coord]
    face: list[Coord] | None = None
    hands_detected: int = Field(strict=True, ge=0, le=2)

    @field_validator("left_hand", "right_hand")
    @classmethod
    def _hand_dims(cls, v: list[float] | None, info) -> list[float] | None:  # noqa: ANN001
        return None if v is None else _check_vector(v, HAND_DIM, info.field_name)

    @field_validator("pose")
    @classmethod
    def _pose_dims(cls, v: list[float]) -> list[float]:
        v = _check_vector(v, POSE_DIM, "pose")
        if all(x == 0.0 for x in v):
            raise ValueError("pose: toàn số 0 (không phát hiện được người)")
        return v

    @field_validator("face")
    @classmethod
    def _face_dims(cls, v: list[float] | None) -> list[float] | None:
        return None if v is None else _check_vector(v, FACE_DIM, "face")

    @model_validator(mode="after")
    def _hands_consistent(self) -> "KeypointFrame":
        n = (self.left_hand is not None) + (self.right_hand is not None)
        if n != self.hands_detected:
            raise ValueError(
                f"hands_detected={self.hands_detected} nhưng có {n} tay khác None"
            )
        return self
