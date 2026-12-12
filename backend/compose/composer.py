"""Ghép câu: chuỗi gloss -> SignTranslation đã xác thực.

Thứ tự xử lý (tiết kiệm token trước, rồi mới gọi LLM):
1. 1 gloss       -> trả thẳng gloss, viết hoa chữ đầu (không gọi LLM).            source="single"
2. cache hit     -> trả kết quả đã lưu.                                            source="cache"
3. gọi LLM, xác thực bằng SignTranslation (kèm context đầu vào). Lỗi parse/xác thực:
   ghi log từng lỗi (JSON lines), retry tối đa max_retries lần, mỗi lần gửi kèm đầu ra lỗi
   + thông báo lỗi ngắn (hoặc không kèm, cho thí nghiệm A).                         source="llm"
4. vẫn lỗi, hoặc lỗi gọi API (mạng/HTTP) -> fallback: nối gloss theo luật.          source="fallback"

Mức xác thực (VALIDATION_LEVEL): "format" chỉ kiểm JSON/kiểu/trường; "format+semantic" (mặc định) thêm kiểm
câu đủ gloss và không suy diễn ý cấm. Mọi dòng log và `trace_attributes()` đều ghi llm_backend (mock|real),
model, prompt_version, validation_level; lỗi được chia nhóm format | semantic | call.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from backend.compose.cache import TranslationCache, cache_key
from backend.compose.prompt import (PROMPT_VERSION, first_messages, format_input, get_prompt, retry_messages,
                                   rule_sentence)
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient, LLMError, LLMResult
from backend.observability.tracing import NOOP, Telemetry
from backend.schemas.gloss import GlossPrediction
from backend.schemas.translation import (SCHEMA_VERSION, SignTranslation, ValidationLevel, error_category, error_items,
                                         get_schema)
from backend.validation_log import ValidationLogger
from backend.vocab import normalize_text

Source = Literal["single", "cache", "llm", "fallback"]
FALLBACK_CONFIDENCE_SCALE = 0.3     # fallback = câu "thô": độ tin cậy thấp có chủ đích


@dataclass
class ComposeResult:
    translation: SignTranslation
    source: Source
    schema_valid: bool = True                       # False chỉ khi fallback từ gloss ngoài từ điển (thí nghiệm B)
    calls: list[LLMResult] = field(default_factory=list)
    errors: list[tuple[int, str, str, str]] = field(default_factory=list)   # (lần thử, loại, trường, thông báo)
    latency_ms: float = 0.0
    # nhãn chạy: ghi vào log và trace để tách số liệu mock khỏi số liệu thật
    llm_backend: str = ""               # "mock" | "real"
    model: str = ""
    prompt_version: str = ""
    validation_level: str = ""
    schema_version: str = ""

    def error_counts(self) -> dict[str, int]:
        out = {"format": 0, "semantic": 0, "call": 0}
        for _, typ, _, _ in self.errors:
            out[error_category(typ)] += 1
        return out

    def trace_attributes(self) -> dict[str, object]:
        """Thuộc tính gắn vào span ghép câu (GĐ5). Không chứa khóa hay header."""
        counts = self.error_counts()
        return {
            "llm.backend": self.llm_backend, "llm.model": self.model,
            "compose.prompt_version": self.prompt_version, "compose.validation_level": self.validation_level,
            "compose.schema_version": self.schema_version,
            "compose.source": self.source, "compose.attempts": self.attempts,
            "compose.first_pass_ok": self.first_pass_ok, "compose.schema_valid": self.schema_valid,
            "compose.errors.format": counts["format"], "compose.errors.semantic": counts["semantic"],
            "compose.errors.call": counts["call"],
            "llm.tokens.input": self.input_tokens, "llm.tokens.output": self.output_tokens,
            "llm.cost_usd": self.cost_usd, "compose.latency_ms": round(self.latency_ms, 2),
        }

    @property
    def attempts(self) -> int:
        return len(self.calls)

    @property
    def retries(self) -> int:
        return max(0, self.attempts - 1)

    @property
    def first_pass_ok(self) -> bool | None:
        """None nếu không gọi LLM (single/cache)."""
        if not self.calls:
            return None
        return not any(a == 1 for a, *_ in self.errors)

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)


def _as_items(glosses: Sequence[GlossPrediction | tuple[str, float]]) -> list[tuple[str, float]]:
    out = []
    for g in glosses:
        if isinstance(g, GlossPrediction):
            out.append((g.gloss, float(g.confidence)))
        else:
            out.append((normalize_text(str(g[0])), float(g[1])))
    return out


class SentenceComposer:
    def __init__(
        self,
        client: LLMClient,
        settings: Settings | None = None,
        cache: TranslationCache | None = None,
        logger: ValidationLogger | None = None,
        max_retries: int | None = None,
        retry_with_error: bool | None = None,
        prompt_version: str = PROMPT_VERSION,
        validation_level: ValidationLevel | None = None,
        telemetry: Telemetry | None = None,
        schema_version: str = SCHEMA_VERSION,
    ) -> None:
        s = settings or get_settings()
        self.client = client
        self.settings = s
        self.below = s.compose_uncertain_below
        self.max_retries = s.compose_max_retries if max_retries is None else max_retries
        self.retry_with_error = s.compose_retry_with_error if retry_with_error is None else retry_with_error
        self.prompt_version = prompt_version
        get_prompt(prompt_version)                 # báo lỗi sớm nếu phiên bản prompt không tồn tại
        self.schema_version = schema_version
        self.schema = get_schema(schema_version)
        self.validation_level: ValidationLevel = validation_level or s.validation_level
        self.telemetry = telemetry or NOOP          # GĐ5: span compose / llm.attempt / compose.fallback
        self.cache = cache if cache is not None else TranslationCache(s.compose_cache_size, s.compose_cache_path)
        self.logger = logger if logger is not None else ValidationLogger(Path(s.compose_log_path), stage="compose",
                                                                         version=prompt_version)
        # mọi dòng log của bước ghép câu mang nhãn backend/model/prompt/mức xác thực (kể cả logger truyền vào)
        self.logger.context.update(self.run_labels)

    @property
    def run_labels(self) -> dict[str, str]:
        return {"llm_backend": self.client.backend_kind, "model": self.client.model,
                "prompt_version": self.prompt_version, "validation_level": self.validation_level,
                "schema_version": self.schema_version}

    @classmethod
    def from_settings(cls, settings: Settings | None = None, **kwargs: object) -> "SentenceComposer":
        s = settings or get_settings()
        return cls(LLMClient.from_settings(s), s, **kwargs)  # type: ignore[arg-type]

    # ------------------------------------------------------------------------------------------
    def compose(self, glosses: Sequence[GlossPrediction | tuple[str, float]]) -> ComposeResult:
        t0 = time.perf_counter()
        items = _as_items(glosses)
        if not items:
            raise ValueError("Chuỗi gloss rỗng: không có gì để ghép")
        tel = self.telemetry
        text = tel.capture_text
        with tel.span("compose", {"openinference.span.kind": "CHAIN", "compose.glosses": len(items),
                                  **({"input.value": format_input(items), "input.mime_type": "text/plain"}
                                     if text else {})}) as sp:
            if len(items) == 1:
                res = self._single(items)
            else:
                pv = (self.prompt_version if self.schema_version == SCHEMA_VERSION
                      else f"{self.prompt_version}+schema-{self.schema_version}")
                key = cache_key(pv, self.client.model, items, self.below, self.validation_level)
                hit = self.cache.get(key)
                res = ComposeResult(hit, "cache") if hit is not None else self._call_llm(items, key)
            res.latency_ms = (time.perf_counter() - t0) * 1000
            labels = self.run_labels
            res.llm_backend, res.model = labels["llm_backend"], labels["model"]
            res.prompt_version, res.validation_level = labels["prompt_version"], labels["validation_level"]
            res.schema_version = labels["schema_version"]
            sp.set({**res.trace_attributes(), "compose.cache_hit": res.source == "cache",
                    **({"output.value": res.translation.sentence_vi} if text else {})})
            if res.source == "fallback":
                sp.error("fallback: " + ", ".join(sorted({typ for _, typ, _, _ in res.errors})))
        return res

    def _single(self, items: list[tuple[str, float]]) -> ComposeResult:
        (g, c), = items
        try:
            t = SignTranslation(glosses=[g], sentence_vi=g[:1].upper() + g[1:], confidence=c,
                                uncertain_glosses=[g] if c < self.below else [])
            return ComposeResult(t, "single")
        except ValidationError as e:
            self._log(e, raw={"glosses": [g]}, attempt=None)
            return self._fallback(items, errors=[(0, *x) for x in error_items(e)])

    def _call_llm(self, items: list[tuple[str, float]], key: str) -> ComposeResult:
        ctx = {"input": items, "uncertain_below": self.below, "semantic": self.validation_level == "format+semantic"}
        calls: list[LLMResult] = []
        errors: list[tuple[int, str, str, str]] = []
        messages = first_messages(items, self.below, self.prompt_version)
        tel = self.telemetry
        for attempt in range(1, self.max_retries + 2):
            with tel.span("llm.attempt", {
                "openinference.span.kind": "LLM", "llm.attempt": attempt, "llm.model_name": self.client.model,
                "llm.provider": self.client.backend.name, "llm.backend": self.client.backend_kind,
                "compose.retry_with_error": self.retry_with_error,
                **({"input.value": messages[-1]["content"], "input.mime_type": "text/plain"} if tel.capture_text else {}),
            }) as sp:
                try:
                    call = self.client.complete(messages, json_mode=True)
                except LLMError as e:
                    errors.append((attempt, f"llm_{e.kind}", "__call__", e.message))
                    self.logger.log(f"llm_{e.kind}", "__call__", e.message, raw_output=None, attempt=attempt,
                                    category="call")
                    sp.set({"llm.outcome": "call", "error.types": [f"llm_{e.kind}"], "http.status_code": e.status})
                    sp.error(f"llm_{e.kind}: {e.message}")
                    break                       # lỗi mạng/HTTP: SDK đã retry ở tầng HTTP -> fallback luôn
                calls.append(call)
                sp.set({"llm.token_count.prompt": call.input_tokens, "llm.token_count.completion": call.output_tokens,
                        "llm.token_count.total": call.input_tokens + call.output_tokens,
                        "llm.tokens_estimated": call.tokens_estimated, "llm.cost_usd": call.cost_usd,
                        "llm.latency_ms": round(call.latency_ms, 2), "http.status_code": call.http_status,
                        **({"output.value": call.text, "output.mime_type": "application/json"} if tel.capture_text
                           else {})})
                try:
                    t = self.schema.model_validate_json(call.text, context=ctx)
                except ValidationError as e:
                    items_err = error_items(e)
                    errors += [(attempt, *x) for x in items_err]
                    self._log(e, raw=call.text, attempt=attempt)
                    cats = sorted({error_category(typ) for typ, _, _ in items_err})
                    sp.set({"llm.outcome": "+".join(cats), "error.types": sorted({typ for typ, _, _ in items_err}),
                            "error.categories": cats})
                    sp.error("xác thực lỗi: " + ", ".join(sorted({typ for typ, _, _ in items_err})))
                    messages = retry_messages(items, self.below, call.text, items_err, self.retry_with_error,
                                              self.prompt_version)
                    continue
                sp.set({"llm.outcome": "ok"})
            self.cache.put(key, t)
            return ComposeResult(t, "llm", calls=calls, errors=errors)
        return self._fallback(items, errors=errors, calls=calls)

    def _fallback(self, items: list[tuple[str, float]], errors: list[tuple[int, str, str, str]],
                  calls: list[LLMResult] | None = None) -> ComposeResult:
        with self.telemetry.span("compose.fallback", {"openinference.span.kind": "CHAIN",
                                                      "fallback.after_attempts": len(calls or []),
                                                      "error.types": sorted({typ for _, typ, _, _ in errors})}):
            return self._fallback_inner(items, errors, calls)

    def _fallback_inner(self, items: list[tuple[str, float]], errors: list[tuple[int, str, str, str]],
                        calls: list[LLMResult] | None = None) -> ComposeResult:
        glosses = [g for g, _ in items]
        mean = sum(c for _, c in items) / len(items)
        data = {"glosses": glosses, "sentence_vi": rule_sentence(glosses),
                "confidence": round(FALLBACK_CONFIDENCE_SCALE * mean, 3),
                "uncertain_glosses": [g for g, c in items if c < self.below]}
        try:
            t, valid = SignTranslation.model_validate(data), True
        except ValidationError:
            # chỉ xảy ra khi gloss đầu vào ngoài từ điển (tắt xác thực công cụ ở thí nghiệm B)
            t, valid = SignTranslation.model_construct(**data), False
        return ComposeResult(t, "fallback", schema_valid=valid, calls=calls or [], errors=errors)

    def _log(self, e: ValidationError, raw: object, attempt: int | None) -> None:
        for typ, fld, msg in error_items(e):
            self.logger.log(typ, fld, msg, raw_output=raw, attempt=attempt, category=error_category(typ))
