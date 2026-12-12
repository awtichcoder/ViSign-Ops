"""Schema đầu ra của bước ghép câu bằng LLM.

Hai nhóm lỗi (ghi log và thống kê riêng, xem `error_category`):

1. format: JSON hỏng, sai kiểu, thiếu/thừa trường, gloss ngoài từ điển, confidence ngoài [0, 1],
   uncertain_glosses không thuộc glosses. Khi có context={"input": [(gloss, confidence), ...]}:
   glosses phải chép đúng chuỗi đầu vào và uncertain_glosses đúng các gloss < ngưỡng (0.6).
   Đây là so khớp giá trị trường, máy kiểm được tuyệt đối, nên thuộc nhóm format.
2. semantic (chỉ khi context có "input" và "semantic" khác False, tức VALIDATION_LEVEL=format+semantic):
   - gloss_missing_in_sentence: mỗi gloss phải có trong câu, dạng chính nó hoặc cách viết được chấp nhận
     (`accepted` trong vocab.json; chữ số cho gloss số đếm; chuỗi số ghép "mười hai" = "12");
   - reinterpretation: câu không chứa khái niệm bị cấm (`forbidden`, `forbidden_global` trong vocab.json),
     ví dụ "vui mừng" không được thành "cảm ơn".
   So khớp không phân biệt hoa/thường và vị trí dấu thanh ("khỏe" = "khoẻ").
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator
from pydantic_core import PydanticCustomError

from backend.vocab import fold_tone, load_vocab, match_key

SCHEMA_VERSION = "v1"        # đổi khi đổi trường/luật của SignTranslation (ghi vào trace và log GĐ5)
UNCERTAIN_BELOW = 0.6
MAX_SENTENCE_CHARS = 300

ValidationLevel = Literal["format", "format+semantic"]
ErrorCategory = Literal["format", "semantic", "call"]
SEMANTIC_ERRORS = frozenset({"gloss_missing_in_sentence", "reinterpretation"})


def error_category(error_type: str) -> ErrorCategory:
    """format (JSON/kiểu/trường) | semantic (thiếu gloss, suy diễn ý cấm) | call (lỗi gọi LLM: mạng/HTTP)."""
    if error_type.startswith("llm_"):
        return "call"
    return "semantic" if error_type in SEMANTIC_ERRORS else "format"


Phrase = tuple[str, ...]


@dataclass(frozen=True)
class GlossRules:
    accepted: dict[str, tuple[Phrase, ...]]     # gloss -> các cụm từ (đã fold) được chấp nhận trong câu
    forbidden: dict[str, tuple[Phrase, ...]]    # gloss -> khái niệm cấm khi gloss này có trong đầu vào
    forbidden_global: tuple[Phrase, ...]
    number: dict[str, int]                      # gloss số đếm -> giá trị


def _phrase(text: str) -> Phrase:
    return tuple(match_key(text).split())


@lru_cache(maxsize=1)
def load_rules() -> GlossRules:
    """Đọc từ vocab.json (file từ điển); không hard-code trong code."""
    v = load_vocab()
    accepted, forbidden, number = {}, {}, {}
    for e in v.glosses:
        forms = [e.gloss, *e.accepted] + ([str(e.number)] if e.number is not None else [])
        accepted[e.gloss] = tuple(dict.fromkeys(_phrase(f) for f in forms))
        forbidden[e.gloss] = tuple(_phrase(f) for f in e.forbidden)
        if e.number is not None:
            number[e.gloss] = e.number
    return GlossRules(accepted, forbidden, tuple(_phrase(f) for f in v.forbidden_global), number)


def syllables(text: str) -> list[str]:
    """Tách câu thành âm tiết/chữ số (chữ thường, không phân biệt vị trí dấu thanh), bỏ dấu câu."""
    return [fold_tone(t) for t in re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).lower())]


def contains_phrase(tokens: list[str], phrase: Phrase | str) -> bool:
    p = _phrase(phrase) if isinstance(phrase, str) else phrase
    return any(tuple(tokens[i: i + len(p)]) == p for i in range(len(tokens) - len(p) + 1))


def numeral(values: list[int]) -> str | None:
    """Chuỗi gloss số liền nhau -> chữ số. [10, 2] -> "12", [2, 10] -> "20", [2, 10, 3] -> "23",
    [1, 2, 3] -> "123" (đọc từng chữ số). Trả None nếu không ghép được rõ ràng."""
    if len(values) < 2:
        return None
    if values.count(10) == 1:
        i = values.index(10)
        before, after = values[:i], values[i + 1:]
        if len(before) > 1 or len(after) > 1 or (before and before[0] == 0) or (after and after[0] == 10):
            return None
        return str((before[0] if before else 1) * 10 + (after[0] if after else 0))
    if 10 in values:
        return None
    return "".join(str(x) for x in values)


def missing_glosses(glosses: list[str], sentence: str, rules: GlossRules | None = None) -> list[str]:
    r = rules or load_rules()
    tokens = syllables(sentence)
    covered: set[int] = set()
    # chuỗi gloss số liền nhau có thể viết thành một số: "mười" + "hai" -> "12"
    i = 0
    while i < len(glosses):
        j = i
        while j < len(glosses) and glosses[j] in r.number:
            j += 1
        if j - i >= 2:
            num = numeral([r.number[g] for g in glosses[i:j]])
            if num is not None and num in tokens:
                covered.update(range(i, j))
        i = max(j, i + 1)
    out = [g for k, g in enumerate(glosses)
           if k not in covered and not any(contains_phrase(tokens, p) for p in r.accepted.get(g, (_phrase(g),)))]
    return list(dict.fromkeys(out))


def forbidden_hits(glosses: list[str], sentence: str, rules: GlossRules | None = None) -> list[str]:
    r = rules or load_rules()
    tokens = syllables(sentence)
    allowed = {p for g in glosses for p in r.accepted.get(g, ())}
    banned = set(r.forbidden_global)
    for g in glosses:
        banned.update(r.forbidden.get(g, ()))
    return sorted(" ".join(b) for b in banned if b not in allowed and contains_phrase(tokens, b))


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
            self._check_against_input(ctx["input"], float(ctx.get("uncertain_below", UNCERTAIN_BELOW)),
                                      semantic=bool(ctx.get("semantic", True)))
        return self

    def _check_against_input(self, items: list[tuple[str, float]], below: float, semantic: bool = True) -> None:
        want = [_canonical_gloss(g) for g, _ in items]
        if self.glosses != want:
            raise PydanticCustomError("gloss_mismatch", "glosses phải đúng chuỗi đầu vào {want}, nhận {got}",
                                      {"want": want, "got": self.glosses})
        want_unc = {g for (g, c) in zip(want, (c for _, c in items)) if c < below}
        if set(self.uncertain_glosses) != want_unc:
            raise PydanticCustomError("uncertain_mismatch",
                                      "uncertain_glosses phải là các gloss có độ tin cậy < {b}: {want}",
                                      {"b": below, "want": sorted(want_unc)})
        if not semantic:
            return
        missing = missing_glosses(want, self.sentence_vi)
        if missing:
            raise PydanticCustomError("gloss_missing_in_sentence",
                                      "câu thiếu ý của gloss {m}: phải dùng chính từ đó (hoặc cách viết được chấp nhận)",
                                      {"m": missing})
        hits = forbidden_hits(want, self.sentence_vi)
        if hits:
            raise PydanticCustomError("reinterpretation",
                                      "câu có từ {h} không có trong gloss đầu vào: không suy diễn sang nghĩa khác",
                                      {"h": hits})


# GĐ6: schema có phiên bản; mỗi phiên bản release chọn một schema trong backend/resources/releases.toml.
# Phiên bản thử nghiệm (ví dụ schema lỗi cho kịch bản canary) đăng ký bằng register_schema ở công cụ chạy kịch bản.
SCHEMAS: dict[str, type[SignTranslation]] = {SCHEMA_VERSION: SignTranslation}


def register_schema(version: str, cls: type[SignTranslation]) -> type[SignTranslation]:
    if not (isinstance(cls, type) and issubclass(cls, SignTranslation)):
        raise TypeError("schema phải kế thừa SignTranslation (phần sau pipeline dùng các trường của nó)")
    if SCHEMAS.get(version, cls) is not cls:
        raise ValueError(f"schema {version} đã có")
    SCHEMAS[version] = cls
    return cls


def get_schema(version: str) -> type[SignTranslation]:
    try:
        return SCHEMAS[version]
    except KeyError:
        raise KeyError(f"không có schema phiên bản '{version}' (có: {sorted(SCHEMAS)})") from None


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
