"""Chuẩn hóa keypoint: toạ độ ảnh thô (RAW) -> toạ độ theo thân người (FEATURE).

Quy tắc (quyết định thiết kế):
- Sửa tỷ lệ khung hình trước: x, z nhân với aspect = W/H để 1 đơn vị theo x
  bằng 1 đơn vị theo y (nếu không, độ rộng vai bị méo theo độ phân giải camera).
- Gốc toạ độ = trung điểm 2 vai (pose 11, 12).
- Đơn vị = độ rộng vai trên mặt phẳng ảnh. Khi vai gần như chồng lên nhau
  (người quay nghiêng) thì dùng dự phòng: 2 x khoảng cách mũi -> trung điểm vai.
- Pose: trừ gốc cả x, y, z. Tay và mặt: trừ gốc x, y; z của MediaPipe cho tay/mặt
  là độ sâu tương đối (so với cổ tay/tâm đầu) nên chỉ chia tỷ lệ, không trừ gốc.
- Bất biến với vị trí và khoảng cách người đứng trước camera.

Có 2 lối vào dùng CHUNG một lõi numpy:
- build_keypoint_frame(): 1 frame -> KeypointFrame (có xác thực Pydantic). Dùng live.
- normalize_raw_sequence(): cả chuỗi (T, 1605) -> (T, 294). Dùng khi huấn luyện.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from backend.keypoints import layout as L
from backend.schemas.keypoint import KeypointFrame

F32 = NDArray[np.float32]

MIN_SHOULDER_WIDTH = 0.02  # theo chiều cao ảnh; nhỏ hơn => người quá xa / quay nghiêng
NOSE_NECK_TO_SHOULDER = 2.0  # độ rộng vai ≈ 2 x (mũi -> trung điểm vai) ở người trưởng thành


class FrameRejected(Exception):
    """Frame không thể chuẩn hóa (trước cả bước Pydantic). Có lý do có cấu trúc."""

    def __init__(self, error_type: str, field: str, message: str) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.field = field
        self.message = message


@dataclass(frozen=True)
class RawParts:
    """Các phần keypoint thô (toạ độ ảnh) của MỘT frame. None = không phát hiện."""

    pose: F32 | None          # (25, 3)
    face: F32 | None          # (468, 3) đầy đủ, hoặc (31, 3) đã rút gọn sẵn
    left_hand: F32 | None     # (21, 3)
    right_hand: F32 | None    # (21, 3)


# ---------------------------------------------------------------------------
# RAW <-> parts
# ---------------------------------------------------------------------------

def _present(block: NDArray[np.floating]) -> bool:
    return bool(np.any(block != 0.0))


def split_raw(raw: NDArray[np.floating]) -> RawParts:
    """Vector RAW 1605 chiều -> RawParts (khối toàn 0 => None)."""
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (L.RAW_DIM,):
        raise FrameRejected("shape_mismatch", "raw", f"cần ({L.RAW_DIM},), nhận {raw.shape}")
    blocks = {
        "pose": raw[L.RAW_POSE].reshape(L.POSE_UPPER_N, 3),
        "face": raw[L.RAW_FACE].reshape(L.FACE_MESH_N, 3),
        "left_hand": raw[L.RAW_LEFT].reshape(L.HAND_N, 3),
        "right_hand": raw[L.RAW_RIGHT].reshape(L.HAND_N, 3),
    }
    return RawParts(**{k: (v if _present(v) else None) for k, v in blocks.items()})


def join_raw(parts: RawParts) -> F32:
    """RawParts -> vector RAW 1605 chiều để lưu trữ (phần thiếu điền 0).

    Mặt phải là face mesh đầy đủ (>= 468 điểm) mới lưu được; mặt đã rút gọn thì điền 0.
    """
    raw = np.zeros(L.RAW_DIM, dtype=np.float32)
    if parts.pose is not None:
        raw[L.RAW_POSE] = parts.pose[: L.POSE_UPPER_N].reshape(-1)
    if parts.face is not None and len(parts.face) >= L.FACE_MESH_N:
        raw[L.RAW_FACE] = parts.face[: L.FACE_MESH_N].reshape(-1)
    if parts.left_hand is not None:
        raw[L.RAW_LEFT] = parts.left_hand.reshape(-1)
    if parts.right_hand is not None:
        raw[L.RAW_RIGHT] = parts.right_hand.reshape(-1)
    return raw


# ---------------------------------------------------------------------------
# Lõi chuẩn hóa (vector hóa theo trục thời gian T)
# ---------------------------------------------------------------------------

def _body_reference(pose: F32) -> tuple[F32, F32, NDArray[np.bool_]]:
    """pose (T, 25, 3) đã sửa aspect -> origin (T, 3), scale (T,), ok (T,)."""
    ls, rs = pose[:, L.LEFT_SHOULDER], pose[:, L.RIGHT_SHOULDER]
    origin = (ls + rs) / 2.0
    width = np.linalg.norm(ls[:, :2] - rs[:, :2], axis=1)
    nose_neck = np.linalg.norm(pose[:, L.NOSE, :2] - origin[:, :2], axis=1)
    fallback = NOSE_NECK_TO_SHOULDER * nose_neck
    scale = np.where(width >= MIN_SHOULDER_WIDTH, width, fallback)
    ok = scale >= MIN_SHOULDER_WIDTH
    return origin, np.where(ok, scale, 1.0).astype(np.float32), ok


def _norm_block(xyz: F32, origin: F32, scale: F32, aspect: float, shift_z: bool) -> F32:
    """xyz (T, N, 3) toạ độ ảnh -> chuẩn hóa. origin đã ở hệ đã sửa aspect."""
    out = xyz.astype(np.float32, copy=True)
    out[..., 0] *= aspect
    out[..., 2] *= aspect
    out[..., 0] -= origin[:, None, 0]
    out[..., 1] -= origin[:, None, 1]
    if shift_z:
        out[..., 2] -= origin[:, None, 2]
    return out / scale[:, None, None]


def _select_face(face: F32) -> F32:
    """(T, 468|478|31, 3) -> (T, 31, 3)."""
    n = face.shape[1]
    if n == L.FACE_SUBSET_N:
        return face
    if n >= L.FACE_MESH_N:
        return face[:, list(L.FACE_SUBSET)]
    raise FrameRejected("shape_mismatch", "face", f"face có {n} điểm, cần 468 hoặc {L.FACE_SUBSET_N}")


def _normalize_arrays(
    pose: F32, face: F32, left: F32, right: F32, aspect: float
) -> tuple[F32, NDArray[np.bool_]]:
    """Lõi: các khối (T, N, 3) toạ độ ảnh -> features (T, 294) và mask frame hợp lệ.

    Khối toàn 0 ở frame nào => frame đó thiếu phần ấy, giữ nguyên 0 trong output.
    """
    pose_c = pose.astype(np.float32, copy=True)
    pose_c[..., 0] *= aspect
    pose_c[..., 2] *= aspect
    origin, scale, ok = _body_reference(pose_c)

    def present(block: F32) -> NDArray[np.bool_]:
        return np.any(block != 0.0, axis=(1, 2))

    pose_present = present(pose)
    parts = []
    for block, shift_z in ((pose, True), (face, False), (left, False), (right, False)):
        normed = _norm_block(block, origin, scale, aspect, shift_z)
        normed[~present(block)] = 0.0
        parts.append(normed.reshape(len(block), -1))
    feats = np.concatenate(parts, axis=1)

    valid = ok & pose_present & np.all(np.isfinite(feats), axis=1)
    valid &= np.max(np.abs(np.nan_to_num(feats, nan=np.inf)), axis=1) <= L.COORD_LIMIT
    feats[~valid] = 0.0
    return feats.astype(np.float32), valid


# ---------------------------------------------------------------------------
# Lối vào 1: từng frame -> KeypointFrame (live / thu dữ liệu)
# ---------------------------------------------------------------------------

def normalize_frame(
    parts: RawParts, timestamp_ms: int, aspect: float = 1.0, strict: bool = True
) -> dict[str, object]:
    """Chuẩn hóa 1 frame -> dict các trường của KeypointFrame (CHƯA xác thực schema).

    strict=True : ném FrameRejected khi không có người hoặc vai suy biến.
    strict=False: không ném — không có pose thì gốc (0,0,0), vai suy biến thì scale=1.
                  Chỉ dùng cho chế độ tắt xác thực (Thí nghiệm B).
    """
    if parts.pose is None:
        if strict:
            raise FrameRejected("no_pose", "pose", "không phát hiện được người (pose)")
        pose = np.zeros((1, L.POSE_UPPER_N, 3), dtype=np.float32)
    else:
        pose = np.asarray(parts.pose, dtype=np.float32)[None]
    if pose.shape != (1, L.POSE_UPPER_N, 3):
        raise FrameRejected("shape_mismatch", "pose", f"pose cần (25, 3), nhận {pose.shape[1:]}")

    pose_c = pose.copy()
    pose_c[..., 0] *= aspect
    pose_c[..., 2] *= aspect
    origin, scale, ok = _body_reference(pose_c)
    if not ok[0] and strict:
        raise FrameRejected(
            "invalid_scale", "pose",
            f"độ rộng vai quá nhỏ (< {MIN_SHOULDER_WIDTH}): người quá xa hoặc quay nghiêng",
        )

    def norm(block: F32 | None, shift_z: bool) -> list[float] | None:
        if block is None:
            return None
        return _norm_block(block[None], origin, scale, aspect, shift_z).reshape(-1).tolist()

    face = None if parts.face is None else _select_face(np.asarray(parts.face)[None])[0]
    left, right = norm(parts.left_hand, False), norm(parts.right_hand, False)
    return {
        "timestamp_ms": int(timestamp_ms),
        "pose": norm(pose[0], True) if parts.pose is not None else pose.reshape(-1).tolist(),
        "face": norm(face, False),
        "left_hand": left,
        "right_hand": right,
        "hands_detected": (left is not None) + (right is not None),
    }


def build_keypoint_frame(parts: RawParts, timestamp_ms: int, aspect: float = 1.0) -> KeypointFrame:
    """Chuẩn hóa 1 frame và dựng KeypointFrame ĐÃ XÁC THỰC.

    Ném FrameRejected nếu không chuẩn hóa được (không có người, vai suy biến),
    ném pydantic.ValidationError nếu kết quả vi phạm schema (sai chiều, NaN, vượt giới hạn).
    """
    # Pydantic kiểm tra số chiều, NaN/Inf, khoảng giá trị và hands_detected.
    return KeypointFrame(**normalize_frame(parts, timestamp_ms, aspect, strict=True))


def frame_to_features(frame: KeypointFrame) -> F32:
    """KeypointFrame -> vector đặc trưng 294 chiều (phần thiếu = 0) cho mô hình."""
    out = np.zeros(L.FEATURE_DIM, dtype=np.float32)
    out[L.FEAT_POSE] = frame.pose
    if frame.face is not None:
        out[L.FEAT_FACE] = frame.face
    if frame.left_hand is not None:
        out[L.FEAT_LEFT] = frame.left_hand
    if frame.right_hand is not None:
        out[L.FEAT_RIGHT] = frame.right_hand
    return out


# ---------------------------------------------------------------------------
# Lối vào 2: cả chuỗi RAW (T, 1605) -> (T, 294) (huấn luyện, nhanh)
# ---------------------------------------------------------------------------

def normalize_raw_sequence(raw: NDArray[np.floating], aspect: float = 1.0) -> tuple[F32, NDArray[np.bool_]]:
    """(T, 1605) -> features (T, 294), valid (T,). Frame không hợp lệ được điền 0.

    Cùng lõi với build_keypoint_frame nên cho kết quả giống hệt (có test kiểm tra).
    """
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim != 2 or raw.shape[1] != L.RAW_DIM:
        raise ValueError(f"cần (T, {L.RAW_DIM}), nhận {raw.shape}")
    t = len(raw)
    pose = raw[:, L.RAW_POSE].reshape(t, L.POSE_UPPER_N, 3)
    face = raw[:, L.RAW_FACE].reshape(t, L.FACE_MESH_N, 3)[:, list(L.FACE_SUBSET)]
    left = raw[:, L.RAW_LEFT].reshape(t, L.HAND_N, 3)
    right = raw[:, L.RAW_RIGHT].reshape(t, L.HAND_N, 3)
    return _normalize_arrays(pose, face, left, right, aspect)


def hands_present(raw: NDArray[np.floating]) -> NDArray[np.bool_]:
    """(T, 1605) -> (T, 2) [trái, phải] có phát hiện tay hay không."""
    raw = np.asarray(raw)
    return np.stack(
        [np.any(raw[:, L.RAW_LEFT] != 0, axis=1), np.any(raw[:, L.RAW_RIGHT] != 0, axis=1)], axis=1
    )
