"""Định dạng lưu một mẫu ký hiệu: <tên>.npy (keypoint RAW) + <tên>.json (metadata).

    data/raw/<nguồn>/<slug>/<tên>.npy   float32, shape (T, 1605) — bố cục voya1605, FPS gốc
                                         (T thay đổi; nội suy về WINDOW_FRAMES bằng window.resample_sequence)
    data/raw/<nguồn>/<slug>/<tên>.json  SampleMeta

<nguồn> = "self" (tự quay) | "qipedc" (trích từ video tham chiếu QIPEDC) | "multi_vsl" (trích từ bộ Multi-VSL,
KHÔNG phân phối lại, xem docs/data_sources.md).
Mẫu tự quay dùng làm tập TEST (split = "test") nằm ở thư mục riêng data/raw/<nguồn>_test/<slug>/ và không bao giờ
được nạp vào train (training.data.load_clips bỏ qua mọi mẫu split = "test", kể cả khi bị đặt nhầm thư mục).
Không lưu video/ảnh — chỉ lưu keypoint (giảm rủi ro riêng tư cho người tham gia).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.keypoints import layout as L

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
META_SCHEMA_VERSION = 3   # v2: thời lượng thay cho số frame cố định; v3: split + session_id, nguồn multi_vsl
Source = Literal["self", "qipedc", "multi_vsl"]
Split = Literal["train", "test"]


class SampleMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta_version: int = META_SCHEMA_VERSION
    layout: str = L.RAW_LAYOUT_NAME
    source: Source
    gloss: str
    gloss_id: int
    slug: str
    signer_id: str                      # mã giả danh (S01…), KHÔNG lưu tên thật
    n_frames: int = Field(gt=0)
    timestamps_ms: list[int]
    fps: float = Field(gt=0)
    frame_width: int = Field(gt=0)
    frame_height: int = Field(gt=0)
    aspect: float = Field(gt=0)         # W / H, dùng khi chuẩn hóa
    valid_frames: list[bool]            # frame có qua KeypointFrame hay không
    hands_detected: list[int]           # 0/1/2 mỗi frame
    origin_file: str | None = None      # video gốc (với nguồn qipedc)
    target_duration_ms: int | None = Field(default=None, gt=0)  # thời lượng quay mục tiêu (nguồn self)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    extractor: str = "mediapipe-holistic-landmarker-float16"
    mediapipe_version: str = ""
    # pipeline frame lúc quay, ví dụ "live:640x360_q80@15fps" (cùng pipeline với lúc chạy thật). None = dữ liệu cũ
    frame_pipeline: str | None = None
    # mẫu tự quay: "train" | "test" (tập test webcam, không bao giờ vào train). None = dữ liệu cũ (coi là train).
    # Nguồn multi_vsl chia theo người ký (cách chia của tác giả, data_collection.multi_vsl), không dùng trường này.
    split: Split | None = None
    session_id: str | None = None       # buổi quay (data_collection.record_session); mỗi buổi chỉ một split

    @model_validator(mode="after")
    def _lengths(self) -> "SampleMeta":
        for name in ("timestamps_ms", "valid_frames", "hands_detected"):
            if len(getattr(self, name)) != self.n_frames:
                raise ValueError(f"{name} phải có {self.n_frames} phần tử")
        ts = self.timestamps_ms
        if any(b <= a for a, b in zip(ts, ts[1:])):
            raise ValueError("timestamps_ms phải tăng dần nghiêm ngặt")
        if self.source == "self" and self.target_duration_ms is None and self.meta_version >= 2:
            raise ValueError("mẫu tự quay cần target_duration_ms")
        if self.split == "test" and self.source != "self":
            raise ValueError("split='test' chỉ dành cho mẫu tự quay")
        if self.target_duration_ms is not None and self.duration_ms < self.target_duration_ms:
            raise ValueError(f"mẫu dài {self.duration_ms} ms < mục tiêu {self.target_duration_ms} ms")
        return self

    @property
    def duration_ms(self) -> int:
        return self.timestamps_ms[-1] - self.timestamps_ms[0]

    @property
    def is_test(self) -> bool:
        return self.split == "test"

    @property
    def folder(self) -> str:
        """Thư mục nguồn: mẫu test tách riêng (<nguồn>_test) để không lẫn vào train."""
        return f"{self.source}_test" if self.is_test else self.source

    @property
    def valid_ratio(self) -> float:
        return sum(self.valid_frames) / self.n_frames

    @property
    def hand_ratio(self) -> float:
        return sum(h > 0 for h in self.hands_detected) / self.n_frames


def save_sample(raw: np.ndarray, meta: SampleMeta, out_root: Path = DATA_RAW, name: str | None = None) -> Path:
    raw = np.asarray(raw, dtype=np.float32)
    if raw.shape != (meta.n_frames, L.RAW_DIM):
        raise ValueError(f"raw cần shape ({meta.n_frames}, {L.RAW_DIM}), nhận {raw.shape}")
    folder = out_root / meta.folder / meta.slug
    folder.mkdir(parents=True, exist_ok=True)
    if name is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        name = f"{meta.signer_id}_{stamp}"
    npy = folder / f"{name}.npy"
    np.save(npy, raw)
    npy.with_suffix(".json").write_text(meta.model_dump_json(indent=1), encoding="utf-8")
    return npy


def load_sample(npy: Path) -> tuple[np.ndarray, SampleMeta]:
    raw = np.load(npy, allow_pickle=False)
    meta = SampleMeta.model_validate_json(npy.with_suffix(".json").read_text(encoding="utf-8"))
    return raw, meta


def delete_sample(npy: Path) -> None:
    npy.unlink(missing_ok=True)
    npy.with_suffix(".json").unlink(missing_ok=True)


def iter_samples(root: Path = DATA_RAW, source: str | None = None) -> list[Path]:
    base = root / source if source else root
    return sorted(base.glob("*/*.npy") if source else base.glob("*/*/*.npy"))


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
