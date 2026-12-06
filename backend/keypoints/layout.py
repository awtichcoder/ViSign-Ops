"""Bố cục keypoint dùng chung cho toàn hệ thống.

Có 2 bố cục:

1. RAW (1605 giá trị / frame) — dùng để LƯU TRỮ (.npy).
   Trùng với bộ VOYA_VSL (Kateht/VOYA_VSL) để dùng chung một pipeline:
       pose  : 25 điểm thân trên (MediaPipe pose 0..24) x (x, y, z)  =   75
       face  : 468 điểm face mesh x (x, y, z)                        = 1404
       left  : 21 điểm tay trái x (x, y, z)                          =   63
       right : 21 điểm tay phải x (x, y, z)                          =   63
   Tọa độ là tọa độ ảnh thô của MediaPipe (x, y trong [0, 1]), phần bị
   thiếu (không phát hiện) được điền 0 — giống quy ước của VOYA_VSL.
   Lưu dạng thô để có thể đổi cách chuẩn hóa sau này mà không phải quay lại.

2. FEATURE (294 giá trị / frame) — dùng cho KeypointFrame và mô hình.
   Đã chuẩn hóa theo vai (gốc = trung điểm 2 vai, đơn vị = độ rộng vai),
   mặt rút gọn còn 31 điểm (lông mày, mắt, môi, mũi, đường viền).
"""

from __future__ import annotations

from typing import Final

COORDS: Final = 3  # x, y, z

# ---- Pose -------------------------------------------------------------------
POSE_UPPER_N: Final = 25  # MediaPipe pose landmarks 0..24 (đến hông)
NOSE: Final = 0
LEFT_SHOULDER: Final = 11
RIGHT_SHOULDER: Final = 12

# ---- Face -------------------------------------------------------------------
FACE_MESH_N: Final = 468  # Tasks API trả 478 (thêm 10 điểm mống mắt) -> cắt còn 468

# Tập điểm mặt rút gọn (chỉ số trong face mesh 468 điểm).
# Đủ để biểu diễn biểu cảm có ý nghĩa ngữ pháp trong NNKH (nhíu mày, mở miệng…).
FACE_SUBSET: Final[tuple[int, ...]] = (
    1,                                  # đầu mũi
    10, 152, 234, 454,                  # trán, cằm, 2 bên má
    70, 105, 107, 300, 334, 336,        # 2 lông mày
    33, 133, 159, 145,                  # mắt (phải của người ký)
    263, 362, 386, 374,                 # mắt (trái của người ký)
    61, 291, 0, 17, 37, 267, 84, 314,   # môi ngoài
    13, 14, 78, 308,                    # môi trong
)
FACE_SUBSET_N: Final = len(FACE_SUBSET)  # 31

# ---- Hands ------------------------------------------------------------------
HAND_N: Final = 21
HAND_DIM: Final = HAND_N * COORDS  # 63

# ---- RAW layout (lưu trữ, tương thích VOYA_VSL) -------------------------------
RAW_POSE = slice(0, POSE_UPPER_N * COORDS)                                   # 0:75
RAW_FACE = slice(RAW_POSE.stop, RAW_POSE.stop + FACE_MESH_N * COORDS)        # 75:1479
RAW_LEFT = slice(RAW_FACE.stop, RAW_FACE.stop + HAND_DIM)                    # 1479:1542
RAW_RIGHT = slice(RAW_LEFT.stop, RAW_LEFT.stop + HAND_DIM)                   # 1542:1605
RAW_DIM: Final = RAW_RIGHT.stop                                              # 1605
RAW_LAYOUT_NAME: Final = "voya1605"

# ---- FEATURE layout (KeypointFrame / mô hình) --------------------------------
POSE_DIM: Final = POSE_UPPER_N * COORDS        # 75
FACE_DIM: Final = FACE_SUBSET_N * COORDS       # 93
FEAT_POSE = slice(0, POSE_DIM)
FEAT_FACE = slice(FEAT_POSE.stop, FEAT_POSE.stop + FACE_DIM)
FEAT_LEFT = slice(FEAT_FACE.stop, FEAT_FACE.stop + HAND_DIM)
FEAT_RIGHT = slice(FEAT_LEFT.stop, FEAT_LEFT.stop + HAND_DIM)
FEATURE_DIM: Final = FEAT_RIGHT.stop           # 294

# Sau chuẩn hóa, toạ độ tính theo "độ rộng vai". Người ngồi trước webcam
# hiếm khi có điểm nào cách gốc quá vài lần độ rộng vai; vượt giới hạn này
# gần như chắc chắn là lỗi phát hiện/chuẩn hóa.
COORD_LIMIT: Final = 10.0

assert RAW_DIM == 1605
assert FEATURE_DIM == 294
assert all(0 <= i < FACE_MESH_N for i in FACE_SUBSET)
assert len(set(FACE_SUBSET)) == FACE_SUBSET_N
