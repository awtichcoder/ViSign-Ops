"""Cấu hình giám sát (backend/resources/monitoring.toml): dashboard, bảng giá, quy tắc cảnh báo.

Mỗi quy tắc là một model Pydantic, phân biệt theo `kind`; sai tên trường hay sai kiểu là lỗi ngay khi khởi động
(không âm thầm bỏ qua quy tắc).
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Severity = Literal["warning", "critical"]
LatencyStat = Literal["p50", "p95", "max", "mean", "last"]


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    severity: Severity = "warning"
    description: str = ""
    # chỉ TẮT khi điều kiện đã hết đúng liên tục ngần này giây (chống bật/tắt liên tục khi số liệu dao động quanh ngưỡng)
    resolve_after_s: float = Field(default=0.0, ge=0)


class LatencyRule(_Rule):
    """Thống kê `stat` của chuỗi `metric` trong `window_s` giây > threshold (cần ít nhất min_samples mẫu)."""

    kind: Literal["latency"]
    metric: str
    stat: LatencyStat = "p95"
    window_s: float = Field(gt=0)
    min_samples: int = Field(default=1, ge=1)
    threshold: float


class RatioRule(_Rule):
    """Số sự kiện numerator / denominator trong `window_s` giây > threshold."""

    kind: Literal["ratio"]
    numerator: str
    denominator: str
    window_s: float = Field(gt=0)
    min_denominator: int = Field(default=1, ge=1)
    threshold: float = Field(ge=0)


class ConsecutiveErrorRule(_Rule):
    """Cùng một loại lỗi (thuộc `categories`) xuất hiện ở n lần thử LLM liên tiếp."""

    kind: Literal["consecutive_error"]
    n: int = Field(ge=2)
    categories: list[Literal["format", "semantic", "call"]] = Field(default_factory=lambda: ["format", "semantic"])


class WindowMeanRule(_Rule):
    """Trung bình chuỗi `metric` trong `window_s` giây > threshold."""

    kind: Literal["window_mean"]
    metric: str
    window_s: float = Field(gt=0)
    min_samples: int = Field(default=1, ge=1)
    threshold: float


class StreakRule(_Rule):
    """n câu liên tiếp có sự kiện `event` (hiện có: fallback)."""

    kind: Literal["streak"]
    event: Literal["fallback"]
    n: int = Field(ge=2)


class GlossRepeatRule(_Rule):
    """Cùng một gloss được phát > n lần trong window_s giây."""

    kind: Literal["gloss_repeat"]
    n: int = Field(ge=1)
    window_s: float = Field(gt=0)


class DailyTokensRule(_Rule):
    """Tổng token (vào + ra) trong ngày (giờ máy) > threshold."""

    kind: Literal["daily_tokens"]
    threshold: int = Field(gt=0)


AlertRule = Annotated[LatencyRule | RatioRule | ConsecutiveErrorRule | WindowMeanRule | StreakRule | GlossRepeatRule
                      | DailyTokensRule, Field(discriminator="kind")]


class DashboardConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    window_s: float = Field(default=60, gt=0)
    history_s: float = Field(default=600, gt=0)
    eval_interval_s: float = Field(default=0.25, ge=0)


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input_per_1m: float = Field(ge=0)
    output_per_1m: float = Field(ge=0)


class PricingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, Price] = Field(default_factory=dict)


class MonitoringConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)
    pricing: PricingConfig = Field(default_factory=PricingConfig)
    alerts: list[AlertRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> "MonitoringConfig":
        ids = [r.id for r in self.alerts]
        dup = sorted({i for i in ids if ids.count(i) > 1})
        if dup:
            raise ValueError(f"id quy tắc cảnh báo bị trùng: {dup}")
        return self

    def rule(self, rule_id: str) -> AlertRule:
        return next(r for r in self.alerts if r.id == rule_id)


def load_monitoring_config(path: Path) -> MonitoringConfig:
    with path.open("rb") as f:
        return MonitoringConfig.model_validate(tomllib.load(f))


def resolve_price(cfg: PricingConfig, model: str, env_input: float = 0.0, env_output: float = 0.0
                  ) -> tuple[Price, str]:
    """-> (giá, nguồn): "env" nếu LLM_PRICE_* trong .env > 0, "table" nếu model có trong bảng, "unknown" nếu chưa có."""
    if env_input > 0 or env_output > 0:
        return Price(input_per_1m=env_input, output_per_1m=env_output), "env"
    if model in cfg.models:
        return cfg.models[model], "table"
    return Price(input_per_1m=0.0, output_per_1m=0.0), "unknown"
