"""Schema đầu ra của Công cụ 2 (mô hình nhận dạng): một gloss nhận ra trong một cửa sổ.

Mọi gloss đi tiếp sang bước gom câu và LLM PHẢI là một GlossPrediction hợp lệ.
Gloss không hợp lệ bị bỏ và ghi log (backend/recognition/validator.py).
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.vocab import load_vocab, normalize_text

Probability = Annotated[float, Field(strict=True, ge=0.0, le=1.0, allow_inf_nan=False)]


class GlossPrediction(BaseModel):
    """- gloss: phải thuộc từ điển 30 từ. Gõ dấu kiểu NFD hoặc khác hoa/thường vẫn nhận,
      nhưng được đưa về đúng chính tả trong vocab.json.
    - confidence: xác suất của gloss trong [0, 1] (không NaN).
    - window_start_ms < window_end_ms: khoảng thời gian (theo đồng hồ luồng) của cửa sổ đã nhận ra gloss.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    gloss: str
    confidence: Probability
    window_start_ms: int = Field(strict=True, ge=0)
    window_end_ms: int = Field(strict=True, ge=0)

    @field_validator("gloss", mode="before")
    @classmethod
    def _in_vocab(cls, v: object) -> str:
        if not isinstance(v, str):
            raise ValueError("gloss phải là chuỗi")
        vocab = load_vocab()
        try:
            return vocab.find(v).gloss
        except KeyError:
            raise ValueError(f"gloss '{normalize_text(v)}' không có trong từ điển {len(vocab)} từ") from None

    @model_validator(mode="after")
    def _window_order(self) -> "GlossPrediction":
        if self.window_end_ms <= self.window_start_ms:
            raise ValueError(f"window_end_ms ({self.window_end_ms}) phải > window_start_ms ({self.window_start_ms})")
        return self
