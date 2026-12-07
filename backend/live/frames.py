"""Tiền xử lý frame dùng chung cho live, phép đo cấu hình và quay dữ liệu.

Mọi nơi đưa frame vào MediaPipe ở chế độ live đều đi qua cùng các bước sau, để dữ liệu huấn luyện giống lúc chạy thật:
    frame camera -> thu nhỏ về (width, height) -> JPEG chất lượng q -> giải mã -> MediaPipe
Trên trình duyệt, bước thu nhỏ và nén làm bằng canvas.toBlob("image/jpeg", q / 100). Ở Python (quay dữ liệu, đo)
làm bằng OpenCV với cùng kích thước và chất lượng.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FrameConfig:
    width: int = 1280
    height: int = 720
    jpeg_quality: int | None = 70      # None = không nén (chỉ dùng khi đo)
    max_fps: float = 15.0              # trình duyệt gửi tối đa ngần này frame/giây

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height}" + (f"_q{self.jpeg_quality}" if self.jpeg_quality else "_raw")


def resize(frame_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if (w, h) == (width, height):
        return frame_bgr
    return cv2.resize(frame_bgr, (width, height), interpolation=cv2.INTER_AREA)


def encode_jpeg(frame_bgr: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise ValueError("không nén được JPEG")
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    """JPEG -> BGR. Ném ValueError nếu dữ liệu không phải ảnh hợp lệ (không ghi nội dung ra log)."""
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"frame không giải mã được ({len(data)} byte)")
    return img


def prepare(frame_bgr: np.ndarray, cfg: FrameConfig) -> np.ndarray:
    """Giả lập đúng đường đi live: thu nhỏ rồi nén/giải nén JPEG (nếu có)."""
    small = resize(frame_bgr, cfg.width, cfg.height)
    if cfg.jpeg_quality is None:
        return small
    return decode_jpeg(encode_jpeg(small, cfg.jpeg_quality))
