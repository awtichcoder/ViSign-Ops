"""Cổng xác thực đầu ra Công cụ 2: GlossPrediction hợp lệ đi tiếp, lỗi bị bỏ và ghi log.

Lỗi thật có thể gặp: gói mô hình cũ có nhãn không còn trong từ điển (ví dụ "đồ uống" sau khi
đổi từ điển v3), xác suất NaN do lỗi số học, cửa sổ thời gian sai thứ tự.
`enabled=False` tắt xác thực (model_construct) cho Thí nghiệm B (RQ2).
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from pydantic import ValidationError

from backend.schemas.gloss import GlossPrediction
from backend.validation_log import ValidationLogger


class GlossValidator:
    def __init__(self, logger: ValidationLogger | None = None, enabled: bool = True) -> None:
        self.logger = logger
        self.enabled = enabled
        self.total = 0
        self.rejected: Counter[str] = Counter()

    def check(self, candidate: dict[str, Any]) -> GlossPrediction | None:
        """Trả GlossPrediction hợp lệ, hoặc None (đã ghi log)."""
        self.total += 1
        if not self.enabled:
            return GlossPrediction.model_construct(**candidate)
        try:
            return GlossPrediction(**candidate)
        except ValidationError as e:
            errors = e.errors(include_url=False)
            self.rejected[errors[0]["type"] if errors else "validation_error"] += 1
            if self.logger is not None:
                self.logger.log_validation_error(e, raw_output=candidate)
            return None

    @property
    def reject_rate(self) -> float:
        return sum(self.rejected.values()) / self.total if self.total else 0.0
