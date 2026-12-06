from __future__ import annotations

import numpy as np
import pytest

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts


def make_parts(
    shift: tuple[float, float] = (0.0, 0.0),
    zoom: float = 1.0,
    left: bool = True,
    right: bool = True,
    face: bool = True,
    seed: int = 0,
) -> RawParts:
    """Người tổng hợp, toạ độ ảnh (aspect = 1). Vai tại (0.4, 0.5) và (0.6, 0.5)."""
    rng = np.random.default_rng(seed)
    center = np.array([0.5, 0.5, 0.0])

    def place(points: np.ndarray) -> np.ndarray:
        p = (points - center) * zoom + center
        p[:, 0] += shift[0]
        p[:, 1] += shift[1]
        return p.astype(np.float32)

    pose = np.zeros((L.POSE_UPPER_N, 3))
    pose[:, :2] = rng.uniform(0.35, 0.65, (L.POSE_UPPER_N, 2))
    pose[:, 2] = rng.uniform(-0.1, 0.1, L.POSE_UPPER_N)
    pose[L.LEFT_SHOULDER] = [0.6, 0.5, 0.0]   # vai trái người ký ở bên phải ảnh
    pose[L.RIGHT_SHOULDER] = [0.4, 0.5, 0.0]
    pose[L.NOSE] = [0.5, 0.35, -0.05]
    hand = np.column_stack([rng.uniform(0.45, 0.55, 21), rng.uniform(0.3, 0.4, 21), rng.uniform(-0.02, 0.02, 21)])
    fm = np.column_stack([rng.uniform(0.45, 0.55, L.FACE_MESH_N), rng.uniform(0.25, 0.4, L.FACE_MESH_N),
                          rng.uniform(-0.03, 0.03, L.FACE_MESH_N)])
    return RawParts(
        pose=place(pose),
        face=place(fm) if face else None,
        left_hand=place(hand + [0.05, 0, 0]) if left else None,
        right_hand=place(hand - [0.05, 0, 0]) if right else None,
    )


@pytest.fixture
def parts() -> RawParts:
    return make_parts()
