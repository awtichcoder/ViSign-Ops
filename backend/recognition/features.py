"""Cửa sổ thời gian -> đặc trưng mô hình. MỘT hàm cho huấn luyện, đánh giá và live."""

from __future__ import annotations

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.normalize import normalize_raw_sequence
from backend.keypoints.window import WINDOW_FRAMES, resample_sequence

FEATURE_DIM = L.FEATURE_DIM
N_POINTS = FEATURE_DIM // 3   # 25 pose + 31 mặt + 21 + 21 = 98 điểm


def window_features(
    raw: np.ndarray,
    timestamps_ms: list[int] | np.ndarray,
    aspect: float,
    span_ms: tuple[float, float] | None = None,
    n: int = WINDOW_FRAMES,
) -> np.ndarray:
    """RAW (T, 1605) + timestamp -> (n, 294) float32.

    Nội suy theo thời gian về n frame (trên span_ms), rồi chuẩn hóa theo vai.
    Frame không hợp lệ (không thấy người, vai suy biến) thành vector 0.
    """
    window = resample_sequence(raw, timestamps_ms, n, span_ms)
    feat, _valid = normalize_raw_sequence(window, aspect)
    return feat
