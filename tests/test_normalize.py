from __future__ import annotations

import numpy as np
import pytest

from backend.keypoints import layout as L
from backend.keypoints.normalize import (
    FrameRejected,
    RawParts,
    build_keypoint_frame,
    frame_to_features,
    join_raw,
    normalize_raw_sequence,
    split_raw,
)
from tests.conftest import make_parts


def feats(parts: RawParts, aspect: float = 1.0) -> np.ndarray:
    return frame_to_features(build_keypoint_frame(parts, 0, aspect))


def test_origin_and_scale(parts: RawParts) -> None:
    f = build_keypoint_frame(parts, 0)
    pose = np.array(f.pose).reshape(25, 3)
    # vai: (0.6,0.5),(0.4,0.5) -> gốc (0.5,0.5), độ rộng 0.2 -> vai tại (±1, 0)
    np.testing.assert_allclose(pose[L.LEFT_SHOULDER, :2], [0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose[L.RIGHT_SHOULDER, :2], [-0.5, 0.0], atol=1e-6)
    np.testing.assert_allclose(pose[L.NOSE, :2], [0.0, -0.75], atol=1e-6)


@pytest.mark.parametrize(("shift", "zoom"), [((0.1, -0.05), 1.0), ((0.0, 0.0), 0.6), ((-0.08, 0.1), 1.3)])
def test_invariant_to_position_and_distance(shift: tuple[float, float], zoom: float) -> None:
    np.testing.assert_allclose(feats(make_parts()), feats(make_parts(shift=shift, zoom=zoom)), atol=1e-4)


def test_aspect_correction() -> None:
    """Cùng một người, camera 16:9: x ảnh bị nén theo 9/16 — sau sửa aspect phải ra như cũ."""
    p = make_parts()
    aspect = 16 / 9

    def squeeze(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        b = a.copy()
        b[:, 0] = (b[:, 0] - 0.5) / aspect + 0.5
        b[:, 2] = b[:, 2] / aspect
        return b

    wide = RawParts(*(squeeze(x) for x in (p.pose, p.face, p.left_hand, p.right_hand)))
    np.testing.assert_allclose(feats(p), feats(wide, aspect), atol=1e-5)
    assert not np.allclose(feats(p), feats(wide, 1.0), atol=1e-3)  # không sửa thì sai


def test_missing_hands_are_none_and_zero() -> None:
    f = build_keypoint_frame(make_parts(left=False), 0)
    assert f.left_hand is None and f.right_hand is not None and f.hands_detected == 1
    v = frame_to_features(f)
    assert v.shape == (L.FEATURE_DIM,) and np.all(v[L.FEAT_LEFT] == 0)


def test_no_pose_rejected() -> None:
    p = make_parts()
    with pytest.raises(FrameRejected) as ei:
        build_keypoint_frame(RawParts(None, p.face, p.left_hand, p.right_hand), 0)
    assert ei.value.error_type == "no_pose"


def test_degenerate_shoulders_use_nose_fallback_or_reject() -> None:
    p = make_parts()
    pose = p.pose.copy()
    pose[L.LEFT_SHOULDER, :2] = pose[L.RIGHT_SHOULDER, :2] = [0.5, 0.5]  # quay nghiêng hẳn
    f = build_keypoint_frame(RawParts(pose, None, None, None), 0)  # mũi cách 0.15 -> scale 0.3
    assert np.array(f.pose).reshape(25, 3)[L.NOSE, 1] == pytest.approx(-0.5, abs=1e-5)
    pose[L.NOSE, :2] = [0.5, 0.5]  # mũi cũng trùng: không chuẩn hóa được
    with pytest.raises(FrameRejected) as ei:
        build_keypoint_frame(RawParts(pose, None, None, None), 0)
    assert ei.value.error_type == "invalid_scale"


def test_split_join_roundtrip(parts: RawParts) -> None:
    raw = join_raw(parts)
    assert raw.shape == (L.RAW_DIM,)
    back = split_raw(raw)
    np.testing.assert_array_equal(back.pose, parts.pose)
    np.testing.assert_array_equal(back.left_hand, parts.left_hand)
    assert split_raw(join_raw(make_parts(right=False))).right_hand is None


def test_frame_and_sequence_paths_agree() -> None:
    """Đường live (từng frame + Pydantic) và đường huấn luyện (cả chuỗi) phải cho cùng kết quả."""
    frames = [make_parts(seed=i, left=i % 2 == 0, shift=(0.01 * i, 0)) for i in range(6)]
    seq = np.stack([join_raw(p) for p in frames])
    seq[3] = 0.0  # 1 frame không có người
    feats_seq, valid = normalize_raw_sequence(seq, aspect=1.0)
    assert valid.tolist() == [True, True, True, False, True, True]
    for i, p in enumerate(frames):
        if i == 3:
            assert np.all(feats_seq[i] == 0)
            continue
        np.testing.assert_allclose(feats_seq[i], feats(p), atol=1e-5)


def test_voya_layout_slices() -> None:
    assert (L.RAW_POSE.start, L.RAW_FACE.start, L.RAW_LEFT.start, L.RAW_RIGHT.start, L.RAW_DIM) == (0, 75, 1479, 1542, 1605)
