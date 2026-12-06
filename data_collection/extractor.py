"""Công cụ 1 (phần thu nhận): MediaPipe Holistic -> keypoint thô (RawParts / RAW 1605).

Dùng MediaPipe Tasks `HolisticLandmarker` (mediapipe >= 0.10.14; API `mp.solutions`
cũ đã bị gỡ khỏi các bản mới). Chế độ VIDEO: xử lý đồng bộ từng frame, timestamp
tăng dần — dùng chung cho webcam và file video.

QUAN TRỌNG: luôn đưa frame CHƯA LẬT vào MediaPipe. Chỉ lật ảnh khi hiển thị
(hiệu ứng gương). Như vậy "tay trái" luôn là tay trái thật của người ký,
nhất quán giữa dữ liệu tự quay, video QIPEDC và luồng từ trình duyệt.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "mediapipe" / "holistic_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
    "holistic_landmarker/float16/latest/holistic_landmarker.task"
)


def ensure_model(path: Path = MODEL_PATH) -> Path:
    """Tải model Holistic (~ 13 MB) ở lần chạy đầu."""
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[extractor] Đang tải model MediaPipe Holistic -> {path}")
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(MODEL_URL, tmp)
    tmp.replace(path)
    return path


@contextlib.contextmanager
def _quiet_native_stderr() -> Iterator[None]:
    """Ẩn ~80 dòng log C++ (LiteRT/XNNPACK) MediaPipe in ra khi tạo/đóng model.

    Biến môi trường GLOG/TF_CPP không tắt được các log này nên chuyển hướng fd 2
    tạm thời; nếu có lỗi thì in lại toàn bộ nội dung đã giữ để không mất thông tin.
    """
    if os.environ.get("VSL_VERBOSE_MEDIAPIPE"):
        yield
        return
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield
        except BaseException:
            os.dup2(saved, 2)
            tmp.seek(0)
            sys.stderr.write(tmp.read().decode("utf-8", "replace"))
            raise
        finally:
            os.dup2(saved, 2)
            os.close(saved)


def _to_array(landmarks: object, n: int | None = None) -> np.ndarray | None:
    """Danh sách NormalizedLandmark -> (N, 3) float32; rỗng -> None."""
    if not landmarks:
        return None
    # Một số phiên bản trả list lồng (mỗi người một list); Holistic chỉ có 1 người.
    if isinstance(landmarks, list) and landmarks and isinstance(landmarks[0], list):
        landmarks = landmarks[0]
        if not landmarks:
            return None
    arr = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)  # type: ignore[attr-defined]
    return arr[:n] if n is not None else arr


class HolisticExtractor:
    """Bọc HolisticLandmarker. Dùng: `with HolisticExtractor() as ex: parts = ex.process(bgr, ts)`."""

    def __init__(
        self,
        model_path: Path | None = None,
        min_detection_confidence: float = 0.5,
        min_hand_confidence: float = 0.5,
    ) -> None:
        options = vision.HolisticLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(ensure_model(model_path or MODEL_PATH))),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=min_detection_confidence,
            min_face_detection_confidence=min_detection_confidence,
            min_hand_landmarks_confidence=min_hand_confidence,
        )
        with _quiet_native_stderr():
            self._landmarker = vision.HolisticLandmarker.create_from_options(options)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> RawParts:
        """Frame BGR (chưa lật) -> RawParts toạ độ ảnh. timestamp phải tăng dần."""
        ts = max(int(timestamp_ms), self._last_ts + 1)  # MediaPipe yêu cầu tăng nghiêm ngặt
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        res = self._landmarker.detect_for_video(image, ts)
        return RawParts(
            pose=_to_array(res.pose_landmarks, L.POSE_UPPER_N),
            face=_to_array(res.face_landmarks, L.FACE_MESH_N),  # bỏ 10 điểm mống mắt
            left_hand=_to_array(res.left_hand_landmarks),
            right_hand=_to_array(res.right_hand_landmarks),
        )

    def close(self) -> None:
        with _quiet_native_stderr():
            self._landmarker.close()

    def __enter__(self) -> "HolisticExtractor":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
