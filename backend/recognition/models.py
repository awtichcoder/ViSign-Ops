"""Hai kiến trúc so sánh ở GĐ2. Cả hai nhận (B, T, 294) và trả logits (B, C).

Nhỏ có chủ đích (~0.3–0.5 triệu tham số) để chạy trên CPU laptop, mỗi cửa sổ vài ms.
"""

from __future__ import annotations

import torch
from torch import nn


class InputProjection(nn.Module):
    """Chuẩn hóa từng frame rồi chiếu 294 -> d. Dropout trên đặc trưng chống học thuộc."""

    def __init__(self, in_dim: int, d: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, d), nn.GELU(), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LSTMClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, d: int = 128, layers: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.proj = InputProjection(in_dim, d, dropout)
        self.rnn = nn.LSTM(d, d, num_layers=layers, batch_first=True, bidirectional=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(nn.LayerNorm(4 * d), nn.Dropout(dropout), nn.Linear(4 * d, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(self.proj(x))
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)   # trung bình + cực đại theo thời gian
        return self.head(pooled)


class TransformerClassifier(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, d: int = 128, layers: int = 3, heads: int = 4,
                 dropout: float = 0.2, max_len: int = 256) -> None:
        super().__init__()
        self.proj = InputProjection(in_dim, d, dropout)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout,
                                           batch_first=True, activation="gelu", norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) + self.pos[:, : x.shape[1]]
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)
        return self.head(self.encoder(h)[:, 0])


ARCHS = {"lstm": LSTMClassifier, "transformer": TransformerClassifier}


def build_model(arch: str, in_dim: int, n_classes: int, **kwargs: object) -> nn.Module:
    if arch not in ARCHS:
        raise ValueError(f"arch phải thuộc {sorted(ARCHS)}")
    return ARCHS[arch](in_dim, n_classes, **kwargs)  # type: ignore[arg-type]


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
