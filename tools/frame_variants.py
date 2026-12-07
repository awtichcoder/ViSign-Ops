"""Chạy MediaPipe Python trên các biến thể frame của cùng video (dùng chung cho live_configs và noise_floor).

Biến thể = thu nhỏ (INTER_AREA) + nén JPEG (đúng `backend.live.frames`, như pipeline live), có thể dịch ảnh vài pixel
trước đó (đo mức nền nhiễu). Cấu hình gốc REFERENCE là 1280×720 không nén, đúng cách trích dữ liệu huấn luyện.
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from backend.keypoints.normalize import join_raw
from backend.live.frames import FrameConfig, decode_jpeg, encode_jpeg, resize
from data_collection.extractor import HolisticExtractor
from tools.mediapipe_parity import VIDEOS, Video, iter_frames

REFERENCE = FrameConfig(1280, 720, None)


def shift_image(frame: np.ndarray, dx: int) -> np.ndarray:
    """Dịch ảnh dx pixel theo chiều ngang, mép lặp lại (không có viền đen)."""
    m = np.float32([[1, 0, dx], [0, 1, 0]])
    return cv2.warpAffine(frame, m, (frame.shape[1], frame.shape[0]), borderMode=cv2.BORDER_REPLICATE)


def run_config(v: Video, cfg: FrameConfig, shift_px: int = 0) -> tuple[np.ndarray, list[float], list[float], list[int]]:
    """-> raw (T, 1605), ms MediaPipe mỗi frame, ms giải mã JPEG, cỡ JPEG (byte).

    Dịch ảnh làm keypoint dịch theo, nhưng đặc trưng đã chuẩn hóa theo vai (gốc = giữa hai vai) nên phép dịch
    triệt tiêu khi so; phần còn lại là độ nhạy của MediaPipe."""
    rows, mp_ms, dec_ms, sizes = [], [], [], []
    with HolisticExtractor() as ex:
        for i, frame in enumerate(iter_frames(v.path)):
            if shift_px:
                frame = shift_image(frame, shift_px)
            small = resize(frame, cfg.width, cfg.height)
            if cfg.jpeg_quality is not None:
                data = encode_jpeg(small, cfg.jpeg_quality)
                sizes.append(len(data))
                t0 = time.perf_counter()
                small = decode_jpeg(data)
                dec_ms.append((time.perf_counter() - t0) * 1000)
            t0 = time.perf_counter()
            parts = ex.process(small, v.ts[i])
            mp_ms.append((time.perf_counter() - t0) * 1000)
            rows.append(join_raw(parts))
    return np.stack(rows), mp_ms, dec_ms, sizes


def load_videos(limit: int | None = None) -> list[Video]:
    """10 video QIPEDC của bài so khớp, đã có fps, cỡ khung và mốc thời gian."""
    from backend.vocab import load_vocab
    from data_collection.download_references import DEFAULT_OUT as REF_DIR

    vocab = load_vocab()
    videos = []
    for gloss, kind in VIDEOS[:limit]:
        e = vocab.find(gloss)
        v = Video(e.qipedc.id, e.gloss, kind, Path(REF_DIR) / "videos" / e.qipedc.filename)
        cap = cv2.VideoCapture(str(v.path))
        v.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        v.w, v.h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        v.ts = [int(round(i * 1000 / v.fps)) for i in range(n)]
        videos.append(v)
    return videos


def run_reference(v: Video) -> list[float]:
    """Chạy cấu hình gốc, gán v.py_raw (và cắt v.ts theo số frame đọc được). -> ms MediaPipe."""
    v.py_raw, ms, _, _ = run_config(v, REFERENCE)
    v.ts = v.ts[: len(v.py_raw)]
    return ms
