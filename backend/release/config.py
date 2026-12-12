"""Cấu hình release (GĐ6): phiên bản = bộ (gói mô hình + phiên bản prompt + phiên bản schema), stable và canary,
tỷ lệ canary, ngưỡng rollback tự động. Đọc từ backend/resources/releases.toml (RELEASE_CONFIG_PATH).
"""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VersionName = Literal["stable", "canary"]


class VersionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bundle: str = Field(min_length=1)   # tên thư mục trong models/recognizer, đường dẫn, hoặc "latest:lstm"
    prompt: str = Field(min_length=1)
    schema_: str = Field(alias="schema", min_length=1)
    enabled: bool = True                # chỉ có ý nghĩa với canary
    note: str = ""

    def fingerprint(self) -> str:
        """Đổi bộ (gói, prompt, schema) = canary mới: trạng thái rollback cũ không còn áp dụng."""
        raw = json.dumps({"bundle": self.bundle, "prompt": self.prompt, "schema": self.schema_}, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class RouterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    canary_percent: float = Field(default=10.0, ge=0, le=100)


class RollbackConfig(BaseModel):
    """Canary bị rollback khi vi phạm MỘT ngưỡng so với stable, và chỉ khi cả hai bên đủ cỡ mẫu tối thiểu."""

    model_config = ConfigDict(extra="forbid")

    auto: bool = True
    check_interval_s: float = Field(default=1.0, gt=0)
    window_s: float = Field(default=900.0, gt=0)          # so sánh trên cửa sổ trượt (s)
    # cỡ mẫu tối thiểu MỖI BÊN
    min_sessions: int = Field(default=3, ge=1)            # số phiên khác nhau (tránh một phiên lạ quyết định)
    min_llm_sentences: int = Field(default=20, ge=1)      # câu có gọi LLM (tỷ lệ pass schema lần đầu, tỷ lệ lỗi)
    min_frames: int = Field(default=300, ge=1)            # frame (p95 độ trễ frame)
    min_sentences_latency: int = Field(default=20, ge=1)  # câu (p95 độ trễ ghép câu)
    min_sentences_real: int = Field(default=100, ge=1)    # LLM thật: thay cho hai cỡ mẫu theo câu ở trên nếu lớn hơn
    min_frames_gloss: int = Field(default=1500, ge=1)     # frame (số gloss mỗi frame)
    # ngưỡng
    first_pass_drop_pp: float = Field(default=10.0, ge=0, le=100)   # pass lần đầu thấp hơn > 10 điểm %
    latency_p95_ratio: float = Field(default=1.30, gt=1)            # p95 cao hơn > 30%
    latency_min_abs_ms: float = Field(default=20.0, ge=0)           # ... và chênh lớn hơn sai số đo
    latency_confidence: float = Field(default=0.95, ge=0, lt=1)     # phần vượt phải lớn hơn sai số đo (0 = tắt)
    error_rate_ratio: float = Field(default=2.0, gt=1)              # tỷ lệ lỗi cao hơn > 2 lần
    error_rate_floor: float = Field(default=0.02, ge=0, le=1)       # stable = 0% thì so với mức sàn này
    gloss_rate_ratio: float = Field(default=0.5, ge=0, lt=1)        # gloss/frame < 0,5 lần stable (0 = tắt)

    def for_backend(self, llm_backend: str) -> "RollbackConfig":
        """LLM thật dao động hơn mock: mọi cỡ mẫu tính theo câu tối thiểu là `min_sentences_real`."""
        if llm_backend != "real":
            return self
        n = self.min_sentences_real
        return self.model_copy(update={"min_llm_sentences": max(n, self.min_llm_sentences),
                                       "min_sentences_latency": max(n, self.min_sentences_latency)})


class GateConfig(BaseModel):
    """Cổng kiểm tra trước phát hành (backend/release/gate.py, chấm bằng tools/release_gate.py)."""

    model_config = ConfigDict(extra="forbid")

    max_drop_pp: float = Field(default=2.0, ge=0, le=100)                 # X: accuracy, macro-F1 thấp hơn stable tối đa
    max_false_emission_increase: float = Field(default=0.0, ge=0)         # gloss phát nhầm / 100 từ, so với stable
    max_first_pass_drop_pp: float = Field(default=0.0, ge=0, le=100)      # pass schema lần đầu (prompt/schema mới)
    test_sources: list[Literal["qipedc", "self_test", "multi_vsl_test"]] = Field(
        default_factory=lambda: ["qipedc", "self_test"], min_length=1)
    windows_per_gloss: int = Field(default=40, ge=1)
    stream_passes: int = Field(default=2, ge=1)
    seed: int = 20261212
    sequences: str = "experiments/sequences/gloss_sequences_v1.json"


class ReleaseConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    router: RouterConfig = Field(default_factory=RouterConfig)
    versions: dict[VersionName, VersionSpec]
    rollback: RollbackConfig = Field(default_factory=RollbackConfig)
    gate: GateConfig = Field(default_factory=GateConfig)

    @model_validator(mode="after")
    def _need_stable(self) -> "ReleaseConfig":
        if "stable" not in self.versions:
            raise ValueError("releases.toml phải có [versions.stable]")
        return self

    @property
    def canary(self) -> VersionSpec | None:
        c = self.versions.get("canary")
        return c if c is not None and c.enabled else None


def load_release_config(path: Path) -> ReleaseConfig:
    with path.open("rb") as f:
        return ReleaseConfig.model_validate(tomllib.load(f))


__all__ = ["GateConfig", "ReleaseConfig", "RollbackConfig", "RouterConfig", "VersionName", "VersionSpec", "load_release_config"]
