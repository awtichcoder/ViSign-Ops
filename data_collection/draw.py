"""Vẽ khung xương keypoint và chữ tiếng Việt lên ảnh (OpenCV + Pillow).

cv2.putText không hỗ trợ dấu tiếng Việt => dùng Pillow với font hệ thống.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts

HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
    (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
POSE_EDGES = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
    (15, 17), (15, 19), (15, 21), (16, 18), (16, 20), (16, 22), (0, 2), (0, 5), (2, 7), (5, 8), (9, 10),
]
# BGR
C_POSE, C_FACE, C_LEFT, C_RIGHT = (200, 200, 200), (120, 200, 120), (255, 140, 40), (40, 120, 255)

_FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Supplemental/Arial.ttf",
]


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for f in _FONT_CANDIDATES:
        if Path(f).exists():
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


TextItem = tuple[str, tuple[int, int], int, tuple[int, int, int]]  # (text, org, size, color BGR)


def put_texts(img: np.ndarray, items: list[TextItem], bg: tuple[int, int, int] | None = (0, 0, 0)) -> None:
    """Vẽ nhiều dòng chữ Unicode (in-place) trong MỘT lần chuyển đổi Pillow (giữ FPS)."""
    if not items:
        return
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for text, org, size, color in items:
        font = _font(size)
        if bg is not None:
            x0, y0, x1, y1 = d.textbbox(org, text, font=font)
            d.rectangle((x0 - 6, y0 - 4, x1 + 6, y1 + 4), fill=bg[::-1])
        d.text(org, text, font=font, fill=color[::-1])
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def put_text(img: np.ndarray, text: str, org: tuple[int, int], size: int = 28,
             color: tuple[int, int, int] = (255, 255, 255), bg: tuple[int, int, int] | None = (0, 0, 0)) -> None:
    put_texts(img, [(text, org, size, color)], bg)


def draw_parts(img: np.ndarray, parts: RawParts, mirror: bool = False) -> None:
    """Vẽ keypoint (toạ độ ảnh [0,1]) lên img (in-place). mirror=True khi ảnh hiển thị đã lật."""
    h, w = img.shape[:2]

    def px(p: np.ndarray) -> tuple[int, int]:
        x = 1.0 - p[0] if mirror else p[0]
        return int(x * w), int(p[1] * h)

    if parts.face is not None:
        face = parts.face if len(parts.face) == L.FACE_SUBSET_N else parts.face[list(L.FACE_SUBSET)]
        for p in face:
            cv2.circle(img, px(p), 1, C_FACE, -1, cv2.LINE_AA)
    if parts.pose is not None:
        for a, b in POSE_EDGES:
            cv2.line(img, px(parts.pose[a]), px(parts.pose[b]), C_POSE, 2, cv2.LINE_AA)
    for hand, color in ((parts.left_hand, C_LEFT), (parts.right_hand, C_RIGHT)):
        if hand is None:
            continue
        for a, b in HAND_EDGES:
            cv2.line(img, px(hand[a]), px(hand[b]), color, 2, cv2.LINE_AA)
        for p in hand:
            cv2.circle(img, px(p), 3, color, -1, cv2.LINE_AA)
