"""Gói mô hình: models/recognizer/<version>/{model.pt, bundle.json}.

Mỗi gói là một đơn vị triển khai độc lập (GĐ6 canary sẽ chọn gói theo version), gồm trọng số,
nhãn, cấu hình cửa sổ/đặc trưng, tham số cửa sổ trượt khuyến nghị và kết quả đánh giá.
Khi nạp, gói được kiểm tra khớp với cửa sổ và bố cục đặc trưng hiện tại của code.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from backend.keypoints.window import TARGET_FPS, WINDOW_FRAMES
from backend.recognition.features import FEATURE_DIM
from backend.recognition.models import build_model

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models" / "recognizer"
BLANK = "_blank"   # lớp "không ký / chuyển tiếp": không bao giờ được phát ra thành gloss
# Suy luận trực tuyến chỉ chạy 1 cửa sổ mỗi lần: PyTorch mặc định dùng mọi nhân (14 trên máy dev)
# làm LSTM chậm hơn 10 lần (31 ms so với 2.6 ms) vì chi phí đồng bộ luồng; chừa nhân cho MediaPipe.
INFER_THREADS = 2


def configure_inference_threads(n: int = INFER_THREADS) -> None:
    """Gọi MỘT lần khi khởi động tiến trình nhận dạng (ảnh hưởng toàn tiến trình, không gọi khi huấn luyện)."""
    torch.set_num_threads(n)


class StreamParams(BaseModel):
    """Tham số cửa sổ trượt (chọn ở training/latency.py)."""

    model_config = ConfigDict(extra="forbid")

    stride_ms: int = Field(gt=0)
    n_stable: int = Field(ge=1)
    threshold: float = Field(ge=0, le=1)
    early_threshold: float | None = Field(default=None, ge=0, le=1)


class BundleConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    arch: str
    arch_kwargs: dict[str, Any] = Field(default_factory=dict)
    labels: list[str]                       # chỉ số lớp -> gloss; lớp cuối là BLANK
    vocab_version: int
    window_frames: int = WINDOW_FRAMES
    target_fps: float = TARGET_FPS
    feature_dim: int = FEATURE_DIM
    stream: StreamParams | None = None
    training: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))


class Predictor:
    """Mô hình đã nạp, ở chế độ suy luận trên CPU."""

    def __init__(self, config: BundleConfig, model: torch.nn.Module) -> None:
        self.config = config
        self.model = model.eval()
        self.labels = config.labels
        self.blank_index = config.labels.index(BLANK)

    @torch.inference_mode()
    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        """(B, T, 294) hoặc (T, 294) -> xác suất (B, C)."""
        x = torch.as_tensor(np.asarray(feats, dtype=np.float32))
        if x.ndim == 2:
            x = x[None]
        return torch.softmax(self.model(x), dim=-1).numpy()

    def time_inference_ms(self, repeats: int = 100) -> float:
        """Thời gian suy luận trung vị cho 1 cửa sổ (ms) trên máy hiện tại."""
        x = np.zeros((1, self.config.window_frames, self.config.feature_dim), np.float32)
        self.predict_proba(x)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.predict_proba(x)
            times.append((time.perf_counter() - t0) * 1000)
        return float(np.median(times))


def save_bundle(model: torch.nn.Module, config: BundleConfig, root: Path = MODELS_DIR) -> Path:
    folder = root / config.version
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / "model.pt")
    (folder / "bundle.json").write_text(config.model_dump_json(indent=1), encoding="utf-8")
    return folder


def update_bundle_config(folder: Path, **changes: Any) -> BundleConfig:
    cfg = BundleConfig.model_validate_json((folder / "bundle.json").read_text(encoding="utf-8"))
    cfg = cfg.model_copy(update=changes)
    BundleConfig.model_validate(cfg.model_dump())
    (folder / "bundle.json").write_text(cfg.model_dump_json(indent=1), encoding="utf-8")
    return cfg


def load_bundle(folder: Path) -> Predictor:
    cfg = BundleConfig.model_validate_json((folder / "bundle.json").read_text(encoding="utf-8"))
    if cfg.window_frames != WINDOW_FRAMES or cfg.feature_dim != FEATURE_DIM or cfg.target_fps != TARGET_FPS:
        raise ValueError(f"gói {cfg.version} dùng cửa sổ {cfg.window_frames} frame/{cfg.feature_dim} chiều, "
                         f"code hiện tại {WINDOW_FRAMES}/{FEATURE_DIM}: cần huấn luyện lại")
    if BLANK not in cfg.labels:
        raise ValueError(f"gói {cfg.version} thiếu lớp {BLANK}")
    model = build_model(cfg.arch, cfg.feature_dim, len(cfg.labels), **cfg.arch_kwargs)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return Predictor(cfg, model)


def find_bundle(arch: str = "lstm", root: Path = MODELS_DIR) -> Path:
    """Gói mới nhất của một kiến trúc (theo created_at)."""
    best: tuple[str, Path] | None = None
    for p in root.glob("*/bundle.json"):
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if cfg.get("arch") == arch and (best is None or cfg["created_at"] > best[0]):
            best = (cfg["created_at"], p.parent)
    if best is None:
        raise FileNotFoundError(f"không có gói mô hình '{arch}' trong {root}: chạy python -m training.train")
    return best[1]


def write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
