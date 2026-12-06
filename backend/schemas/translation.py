"""Schema đầu ra của bước ghép câu bằng LLM.

Hai tầng kiểm tra:
1. Nội tại (luôn chạy): JSON đúng 4 trường, gloss thuộc từ điển, confidence trong [0, 1],
   uncertain_glosses ⊆ glosses, câu không rỗng.
2. Theo đầu vào (khi truyền context={"input": [(gloss, confidence), ...]}):
   - glosses phải đúng chuỗi gloss đầu vào (cùng thứ tự);
   - uncertain_glosses phải đúng các gloss có độ tin cậy < ngưỡng (mặc định 0.6);
   - mỗi gloss phải xuất hiện trong câu (chính nó hoặc biến thể ở gloss_rules.json): không bỏ ý;
   - câu không chứa khái niệm bị cấm suy diễn, ví dụ "vui mừng" không được thành "cảm ơn".

Mỗi lỗi có `type` riêng (gloss_mismatch, uncertain_mismatch, gloss_missing_in_sentence,
reinterpretation, ...) để log và thống kê theo loại lỗi.
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticCustomError

from backend.vocab import load_vocab, normalize_text

RULES_PATH = Path(__file__).resolve().parents[1] / "resources" / "gloss_rules.json"
UNCERTAIN_BELOW = 0.6
MAX_SENTENCE_CHARS = 300


@lru_cache(maxsize=1)
def load_rules() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    data = json.loads(RULES_PATH.read_text(encoding="utf-8"))
    surface = {normalize_text(k): [normalize_text(x) for x in v] for k, v in data["surface"].items()}
    forbidden = {normalize_text(k) if k != "_global" else k: [normalize_text(x) for x in v]
                 for k, v in data["forbidden"].items()}
    return surface, forbidden


def syllables(text: str) -> list[str]:
    """Tách câu thành âm tiết/chữ số (chữ thường, NFC), bỏ dấu câu."""
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).lower())


def contains_phrase(tokens: list[str], phrase: str) -> bool:
    p = phrase.split()
    return any(tokens[i: i + len(p)] == p for i in range(len(tokens) - len(p) + 1))


def _canonical_gloss(v: object) -> str:
    if not isinstance(v, str):
        raise PydanticCustomError("gloss_type", "gloss phải là chuỗi")
    try:
        return load_vocab().find(v).gloss
    except KeyError:
        raise PydanticCustomError("gloss_not_in_vocab", "gloss '{g}' không có trong từ điển", {"g": v}) from None


class SignTranslation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)

    glosses: list[str] = Field(min_length=1)
    sentence_vi: str = Field(min_length=1, max_length=MAX_SENTENCE_CHARS)
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    uncertain_glosses: list[str]

    @field_validator("glosses", "uncertain_glosses", mode="before")
    @classmethod
    def _gloss_list(cls, v: object) -> object:
        if not isinstance(v, list):
            return v          # để pydantic báo list_type
        return [_canonical_gloss(x) for x in v]

    @field_validator("confidence", mode="before")
    @classmethod
    def _number_only(cls, v: object) -> object:
        # LLM trả "0.8" (chuỗi) hoặc true/false là sai định dạng, không tự ép kiểu
        if isinstance(v, (str, bool)):
            raise PydanticCustomError("confidence_type", "confidence phải là số trong [0, 1], không phải chuỗi")
        return v

    @model_validator(mode="after")
    def _consistency(self, info: ValidationInfo) -> "SignTranslation":
        extra = [g for g in self.uncertain_glosses if g not in self.glosses]
        if extra:
            raise PydanticCustomError("uncertain_not_subset", "uncertain_glosses có gloss không nằm trong glosses: {x}",
                                      {"x": extra})
        ctx: dict[str, Any] = info.context or {}
        if "input" in ctx:
            self._check_against_input(ctx["input"], float(ctx.get("uncertain_below", UNCERTAIN_BELOW)))
        return self

    def _check_against_input(self, items: list[tuple[str, float]], below: float) -> None:
        want = [_canonical_gloss(g) for g, _ in items]
        if self.glosses != want:
            raise PydanticCustomError("gloss_mismatch", "glosses phải đúng chuỗi đầu vào {want}, nhận {got}",
                                      {"want": want, "got": self.glosses})
        want_unc = {g for (g, c) in zip(want, (c for _, c in items)) if c < below}
        if set(self.uncertain_glosses) != want_unc:
            raise PydanticCustomError("uncertain_mismatch",
                                      "uncertain_glosses phải là các gloss có độ tin cậy < {b}: {want}",
                                      {"b": below, "want": sorted(want_unc)})
        surface, forbidden = load_rules()
        tokens = syllables(self.sentence_vi)
        missing = [g for g in dict.fromkeys(want)
                   if not any(contains_phrase(tokens, s) for s in surface.get(normalize_text(g), [normalize_text(g)]))]
        if missing:
            raise PydanticCustomError("gloss_missing_in_sentence",
                                      "câu thiếu ý của gloss {m}: phải dùng chính từ đó (hoặc biến thể của nó)",
                                      {"m": missing})
        allowed = {s for g in want for s in surface.get(normalize_text(g), [normalize_text(g)])}
        banned = list(forbidden.get("_global", []))
        for g in want:
            banned += forbidden.get(normalize_text(g), [])
        hits = sorted({b for b in banned if b not in allowed and contains_phrase(tokens, b)})
        if hits:
            raise PydanticCustomError("reinterpretation",
                                      "câu có từ {h} không có trong gloss đầu vào: không suy diễn sang nghĩa khác",
                                      {"h": hits})


# Lỗi cấp mô hình (model_validator) không có loc -> gán trường để log "trường bị lỗi" có nghĩa
_ROOT_ERROR_FIELD = {
    "uncertain_not_subset": "uncertain_glosses",
    "gloss_mismatch": "glosses",
    "uncertain_mismatch": "uncertain_glosses",
    "gloss_missing_in_sentence": "sentence_vi",
    "reinterpretation": "sentence_vi",
}


def error_items(err: Any) -> list[tuple[str, str, str]]:
    """ValidationError -> [(loại lỗi, trường, thông báo)] gọn, dùng cho log và thông báo retry."""
    out = []
    for e in err.errors(include_url=False, include_input=False):
        loc = ".".join(str(p) for p in e.get("loc", ()))
        out.append((e["type"], loc or _ROOT_ERROR_FIELD.get(e["type"], "__root__"), e["msg"]))
    return out
