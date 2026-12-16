from __future__ import annotations

import numpy as np
import pytest

from backend.keypoints import layout as L
from backend.keypoints.normalize import join_raw
from backend.keypoints.window import (
    TARGET_FPS,
    WINDOW_FRAMES,
    WINDOW_MS,
    resample_sequence,
    segment_duration_ms,
    signing_segment,
)
from tests.conftest import make_parts


def test_window_constants() -> None:
    assert WINDOW_FRAMES == 80 and TARGET_FPS == 30.0 and WINDOW_MS == 2667


def _ramp(t_ms: np.ndarray) -> np.ndarray:
    """Chuỗi RAW: pose = 1 + t (giây), tay phải = 1 + 2t. Cộng 1 vì khối toàn 0 nghĩa là 'thiếu'."""
    raw = np.zeros((len(t_ms), L.RAW_DIM), np.float32)
    raw[:, L.RAW_POSE] = (1 + t_ms / 1000)[:, None]
    raw[:, L.RAW_RIGHT] = (1 + 2 * t_ms / 1000)[:, None]
    return raw


@pytest.mark.parametrize("fps", [15, 23.976, 29.97])
def test_resample_linear_any_fps(fps: float) -> None:
    t = np.arange(0, 2667 + 1, 1000 / fps)
    out = resample_sequence(_ramp(t), t, WINDOW_FRAMES)
    assert out.shape == (WINDOW_FRAMES, L.RAW_DIM)
    expected = np.linspace(t[0], t[-1], WINDOW_FRAMES) / 1000
    np.testing.assert_allclose(out[:, 0], 1 + expected, atol=1e-5)
    np.testing.assert_allclose(out[:, L.RAW_RIGHT.start], 1 + 2 * expected, atol=1e-5)


def test_resample_short_sample_is_stretched() -> None:
    t = np.arange(10) * 100.0                          # 10 frame -> 80 frame
    out = resample_sequence(_ramp(t), t, 80)
    assert out.shape == (80, L.RAW_DIM) and out[0, 0] == 1 and abs(out[-1, 0] - 1.9) < 1e-6


def test_resample_does_not_blend_missing_hand() -> None:
    t = np.arange(10) * 100.0
    raw = _ramp(t)
    raw[5:, L.RAW_RIGHT] = 0                            # tay phải biến mất từ frame 5
    out = resample_sequence(raw, t, 19)                 # điểm đích rơi đúng giữa 2 frame
    right = out[:, L.RAW_RIGHT]
    present = np.any(right != 0, axis=1)
    # frame đích có tay: giá trị = nội suy hoặc frame gần nhất (sai số ≤ nửa bước 0.1 s × 2), không bị kéo về 0
    grid = np.linspace(0, 900, 19) / 1000
    np.testing.assert_allclose(right[present, 0], 1 + 2 * grid[present], atol=0.1 + 1e-6)
    assert right[present, 0].min() >= 1.0
    assert not present[-1] and present[0]
    assert np.all(right[~present] == 0)


def test_resample_rejects_bad_input() -> None:
    t = np.array([0.0, 100, 100])
    with pytest.raises(ValueError):
        resample_sequence(np.zeros((3, L.RAW_DIM)), t)
    with pytest.raises(ValueError):
        resample_sequence(np.zeros((3, 10)), np.arange(3.0))
    assert resample_sequence(np.ones((1, L.RAW_DIM)), [0], 5).shape == (5, L.RAW_DIM)


def test_signing_segment_hands_and_motion() -> None:
    """Tay thấy ở frame 10..59, nhưng chỉ chuyển động ở 20..40 -> đoạn ký ≈ 20..41."""
    rows = []
    for i in range(70):
        p = make_parts(seed=0, left=False, right=10 <= i < 60)
        pose = p.pose.copy()
        if 20 <= i <= 40:
            pose[16, 0] += 0.02 * (i - 20)              # cổ tay phải di chuyển ~0.6 vai/giây... nhanh hơn
            pose[16, 1] += 0.02 * (i - 20)
        else:
            pose[16, :2] += 0.02 * (min(max(i, 20), 40) - 20)
        rows.append(join_raw(p.__class__(pose=pose, face=p.face, left_hand=p.left_hand, right_hand=p.right_hand)))
    raw = np.stack(rows)
    t = np.arange(70) * 1000 / 30
    seg = signing_segment(raw, t, 1.0)
    assert seg is not None and 18 <= seg[0] <= 22 and 39 <= seg[1] <= 43
    assert abs(segment_duration_ms(t, seg, 30) - (seg[1] - seg[0] + 1) * 1000 / 30) < 1e-6


def test_signing_segment_no_hands() -> None:
    raw = np.stack([join_raw(make_parts(left=False, right=False)) for _ in range(5)])
    assert signing_segment(raw, np.arange(5) * 33.0, 1.0) is None
