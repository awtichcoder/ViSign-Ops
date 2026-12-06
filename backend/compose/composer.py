"""Ghép câu: chuỗi gloss -> SignTranslation đã xác thực.

Thứ tự xử lý (tiết kiệm token trước, rồi mới gọi LLM):
1. 1 gloss       -> trả thẳng gloss, viết hoa chữ đầu (không gọi LLM).            source="single"
2. cache hit     -> trả kết quả đã lưu.                                            source="cache"
3. gọi LLM, xác thực bằng SignTranslation (kèm context đầu vào). Lỗi parse/xác thực:
   ghi log từng lỗi (JSON lines), retry tối đa max_retries lần, mỗi lần gửi kèm đầu ra lỗi
   + thông báo lỗi ngắn (hoặc không kèm, cho thí nghiệm A).                         source="llm"
4. vẫn lỗi, hoặc lỗi gọi API (mạng/HTTP) -> fallback: nối gloss theo luật.          source="fallback"
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import ValidationError

from backend.compose.cache import TranslationCache, cache_key
from backend.compose.prompt import PROMPT_VERSION, first_messages, retry_messages, rule_sentence
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient, LLMError, LLMResult
from backend.schemas.gloss import GlossPrediction
from backend.schemas.translation import SignTranslation, error_items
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
    ) -> None:
        s = settings or get_settings()
        self.client = client
        self.settings = s
        self.below = s.compose_uncertain_below
        self.max_retries = s.compose_max_retries if max_retries is None else max_retries
        self.retry_with_error = s.compose_retry_with_error if retry_with_error is None else retry_with_error
        self.prompt_version = prompt_version
        self.cache = cache if cache is not None else TranslationCache(s.compose_cache_size, s.compose_cache_path)
        self.logger = logger if logger is not None else ValidationLogger(Path(s.compose_log_path), stage="compose",
                                                                         version=prompt_version)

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
        if len(items) == 1:
            res = self._single(items)
        else:
            key = cache_key(self.prompt_version, self.client.model, items, self.below)
            hit = self.cache.get(key)
            res = ComposeResult(hit, "cache") if hit is not None else self._call_llm(items, key)
        res.latency_ms = (time.perf_counter() - t0) * 1000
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
        ctx = {"input": items, "uncertain_below": self.below}
        calls: list[LLMResult] = []
        errors: list[tuple[int, str, str, str]] = []
        messages = first_messages(items, self.below)
        for attempt in range(1, self.max_retries + 2):
            try:
                call = self.client.complete(messages, json_mode=True)
            except LLMError as e:
                errors.append((attempt, f"llm_{e.kind}", "__call__", e.message))
                self.logger.log(f"llm_{e.kind}", "__call__", e.message, raw_output=None, attempt=attempt)
                break                       # lỗi mạng/HTTP: SDK đã retry ở tầng HTTP -> fallback luôn
            calls.append(call)
            try:
                t = SignTranslation.model_validate_json(call.text, context=ctx)
            except ValidationError as e:
                items_err = error_items(e)
                errors += [(attempt, *x) for x in items_err]
                self._log(e, raw=call.text, attempt=attempt)
                messages = retry_messages(items, self.below, call.text, items_err, self.retry_with_error)
                continue
            self.cache.put(key, t)
            return ComposeResult(t, "llm", calls=calls, errors=errors)
        return self._fallback(items, errors=errors, calls=calls)

    def _fallback(self, items: list[tuple[str, float]], errors: list[tuple[int, str, str, str]],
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
            self.logger.log(typ, fld, msg, raw_output=raw, attempt=attempt)
