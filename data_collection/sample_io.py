"""Định dạng lưu một mẫu ký hiệu: <tên>.npy (keypoint RAW) + <tên>.json (metadata).

    data/raw/<nguồn>/<slug>/<tên>.npy   float32, shape (T, 1605) — bố cục voya1605
    data/raw/<nguồn>/<slug>/<tên>.json  SampleMeta

<nguồn> = "self" (tự quay) | "qipedc" (trích từ video tham chiếu QIPEDC).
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
META_SCHEMA_VERSION = 1


class SampleMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    meta_version: int = META_SCHEMA_VERSION
    layout: str = L.RAW_LAYOUT_NAME
    source: Literal["self", "qipedc"]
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
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    extractor: str = "mediapipe-holistic-landmarker-float16"
    mediapipe_version: str = ""

    @model_validator(mode="after")
    def _lengths(self) -> "SampleMeta":
        for name in ("timestamps_ms", "valid_frames", "hands_detected"):
            if len(getattr(self, name)) != self.n_frames:
                raise ValueError(f"{name} phải có {self.n_frames} phần tử")
        return self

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
    folder = out_root / meta.source / meta.slug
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
