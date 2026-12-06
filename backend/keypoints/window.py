"""Trục thời gian: độ dài cửa sổ, tìm đoạn ký, nội suy chuỗi keypoint về N frame.

Một nguồn sự thật cho số frame. Thu dữ liệu, huấn luyện và nhận dạng live đều đọc
từ đây, nên đổi cửa sổ chỉ cần sửa một chỗ.

Cửa sổ = WINDOW_FRAMES frame ở TARGET_FPS (= WINDOW_MS mili giây). Mọi chuỗi (webcam 15–30
FPS, video QIPEDC 23.976/29.97 FPS) được nội suy THEO THỜI GIAN về đúng WINDOW_FRAMES frame.
Mẫu ngắn hơn bị kéo giãn, mẫu dài hơn bị nén lại. Cách chọn WINDOW_FRAMES: docs/data_sources.md §5.
"""

from __future__ import annotations

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.normalize import hands_present, normalize_raw_sequence

TARGET_FPS = 30.0
WINDOW_FRAMES = 80                                    # phủ ~95% thời lượng ký của 30 từ tham chiếu
WINDOW_MS = int(round(WINDOW_FRAMES * 1000 / TARGET_FPS))   # 2667 ms

# Tìm đoạn ký: cổ tay di chuyển nhanh hơn ngưỡng (đơn vị: độ rộng vai / giây)
MOTION_SPEED = 0.5
MOTION_SMOOTH = 5     # trung bình trượt (frame) để bỏ rung nhiễu

_RAW_BLOCKS = (L.RAW_POSE, L.RAW_FACE, L.RAW_LEFT, L.RAW_RIGHT)


def resample_sequence(
    raw: np.ndarray,
    timestamps_ms: list[int] | np.ndarray,
    n: int = WINDOW_FRAMES,
    span_ms: tuple[float, float] | None = None,
) -> np.ndarray:
    """(T, 1605) theo timestamp bất kỳ -> (n, 1605) cách đều trên span_ms (mặc định [t_đầu, t_cuối]).

    span_ms cho phép lấy đúng một cửa sổ thời gian, ví dụ 2.67 s gần nhất (live) hoặc một
    đoạn cắt ngẫu nhiên (tăng cường dữ liệu). Điểm nằm ngoài dữ liệu lấy frame ở biên gần nhất.

    Xử lý từng khối (pose, mặt, tay trái, tay phải) riêng vì khối bị thiếu được lưu là 0:
    - frame đích lấy trạng thái có/không của frame nguồn GẦN NHẤT;
    - nếu có, nội suy tuyến tính khi cả hai frame kề đều có khối đó, ngược lại lấy frame gần nhất.
    Nhờ vậy không sinh ra keypoint "nửa thật nửa 0" khi tay vừa xuất hiện hoặc biến mất.
    """
    raw = np.asarray(raw, dtype=np.float32)
    t = np.asarray(timestamps_ms, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != L.RAW_DIM or len(raw) != len(t) or len(raw) == 0:
        raise ValueError(f"cần raw (T, {L.RAW_DIM}) và T timestamp, nhận {raw.shape} / {len(t)}")
    if n <= 0:
        raise ValueError("n phải > 0")
    if len(raw) == 1 or t[-1] <= t[0]:
        return np.repeat(raw[:1], n, axis=0)
    if np.any(np.diff(t) <= 0):
        raise ValueError("timestamps_ms phải tăng dần nghiêm ngặt")

    a, b = span_ms if span_ms is not None else (t[0], t[-1])
    if b <= a:
        raise ValueError("span_ms phải có đầu < cuối")
    grid = np.clip(np.linspace(a, b, n), t[0], t[-1])
    hi = np.clip(np.searchsorted(t, grid, side="left"), 1, len(t) - 1)
    lo = hi - 1
    w = ((grid - t[lo]) / (t[hi] - t[lo]))[:, None]
    nearest = np.where(w[:, 0] < 0.5, lo, hi)

    out = np.zeros((n, L.RAW_DIM), dtype=np.float32)
    for block in _RAW_BLOCKS:
        x = raw[:, block]
        present = np.any(x != 0, axis=1)
        both = present[lo] & present[hi]
        lin = (1 - w) * x[lo] + w * x[hi]
        val = np.where(both[:, None], lin, x[nearest])
        out[:, block] = val * present[nearest][:, None]
    return out


def signing_segment(raw: np.ndarray, timestamps_ms: list[int] | np.ndarray, aspect: float) -> tuple[int, int] | None:
    """Chỉ số [đầu, cuối] (bao gồm) của đoạn đang ký trong một chuỗi.

    Đoạn ký = giao của (a) đoạn có thấy tay và (b) đoạn cổ tay chuyển động nhanh hơn
    MOTION_SPEED. (a) bỏ đoạn tay còn ngoài khung; (b) bỏ đoạn tay đặt yên chờ
    (nhiều video QIPEDC thấy tay suốt cả video). Giao rỗng thì dùng (a). Không thấy tay thì None.
    """
    t = np.asarray(timestamps_ms, dtype=np.float64) / 1000.0
    hand_idx = np.flatnonzero(hands_present(raw).any(axis=1))
    if len(hand_idx) == 0:
        return None
    a0, a1 = int(hand_idx[0]), int(hand_idx[-1])
    if len(raw) < 3:
        return a0, a1
    feat, _ = normalize_raw_sequence(raw, aspect)
    wrists = feat[:, L.FEAT_POSE].reshape(len(feat), -1, 3)[:, [15, 16], :2]
    speed = np.linalg.norm(np.diff(wrists, axis=0), axis=2).max(axis=1) / np.maximum(np.diff(t), 1e-6)
    k = min(MOTION_SMOOTH, len(speed))
    speed = np.convolve(speed, np.ones(k) / k, mode="same")
    moving = np.flatnonzero(speed > MOTION_SPEED)
    if len(moving) == 0:
        return a0, a1
    s, e = max(a0, int(moving[0])), min(a1, int(moving[-1]) + 1)
    return (s, e) if s <= e else (a0, a1)


def segment_duration_ms(timestamps_ms: list[int] | np.ndarray, seg: tuple[int, int], fps: float) -> float:
    """Thời lượng đoạn [đầu, cuối], tính cả độ dài của frame cuối."""
    t = np.asarray(timestamps_ms, dtype=np.float64)
    return float(t[seg[1]] - t[seg[0]] + 1000.0 / fps)
