"""Bản tin keypoint trình duyệt gửi về backend (GĐ4), xem frontend/src/mediapipe/keypoints.js.

    {"v": 1, "ts": 1234, "aspect": 1.777, "pose": [75 số] | null, "face": [1404 số] | null,
     "left_hand": [63 số] | null, "right_hand": [63 số] | null}

Khối null = MediaPipe không phát hiện -> None trong RawParts -> điền 0 khi ghép RAW 1605 (giống bản Python).
Sai số điểm (ví dụ mặt 478 điểm chưa cắt về 468) bị từ chối ở đây, trước khi tới chuẩn hóa.
"""

from __future__ import annotations

import math

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts

MESSAGE_VERSION = 1
RAW_COORD_LIMIT = 10.0       # tọa độ ảnh chuẩn hóa thường trong [0, 1]; vượt xa là dữ liệu hỏng

_EXPECTED = {"pose": L.POSE_UPPER_N * 3, "face": L.FACE_MESH_N * 3, "left_hand": L.HAND_DIM, "right_hand": L.HAND_DIM}


class KeypointMessage(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    v: int = Field(default=MESSAGE_VERSION, ge=1, le=MESSAGE_VERSION)
    ts: int = Field(ge=0)
    aspect: float = Field(gt=0.2, lt=5.0)
    pose: list[float] | None = None
    face: list[float] | None = None
    left_hand: list[float] | None = None
    right_hand: list[float] | None = None

    @field_validator("pose", "face", "left_hand", "right_hand")
    @classmethod
    def _block(cls, v: list[float] | None, info) -> list[float] | None:  # noqa: ANN001
        if v is None:
            return None
        want = _EXPECTED[info.field_name]
        if len(v) != want:
            raise ValueError(f"{info.field_name} cần {want} số ({want // 3} điểm x 3), nhận {len(v)}")
        if not all(math.isfinite(x) and abs(x) <= RAW_COORD_LIMIT for x in v):
            raise ValueError(f"{info.field_name} có giá trị không hữu hạn hoặc vượt ±{RAW_COORD_LIMIT}")
        return v

    def to_parts(self) -> RawParts:
        def arr(block: list[float] | None) -> np.ndarray | None:
            return None if block is None else np.asarray(block, dtype=np.float32).reshape(-1, 3)

        return RawParts(pose=arr(self.pose), face=arr(self.face), left_hand=arr(self.left_hand),
                        right_hand=arr(self.right_hand))
