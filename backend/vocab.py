"""Từ điển gloss dùng chung (thu dữ liệu, huấn luyện, xác thực GlossPrediction)."""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

VOCAB_PATH = Path(__file__).parent / "resources" / "vocab.json"
QIPEDC_BASE = "https://qipedc.moet.gov.vn"
_QIPEDC_ID = re.compile(r"^(?P<base>[DW]\d{4,5})(?P<suffix>[BNT]?)$")


class QipedcRef(BaseModel):
    """Video tham chiếu duy nhất trên QIPEDC. Chính sách dữ liệu: chỉ biến thể miền Nam.

    Hậu tố mã: N = Nam, B = Bắc, T = Trung; không hậu tố = QIPEDC chỉ có một video,
    không ghi vùng miền. Ràng buộc kiểm tra ở đây để không ai lỡ thêm mã Bắc/Trung.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=_QIPEDC_ID.pattern)
    word: str = Field(min_length=1)       # tên mục trên QIPEDC
    region: Literal["nam", "khong_ghi"]

    @model_validator(mode="after")
    def _southern_only(self) -> "QipedcRef":
        suffix = _QIPEDC_ID.match(self.id).group("suffix")  # type: ignore[union-attr]
        if suffix in ("B", "T"):
            raise ValueError(f"{self.id}: biến thể {'Bắc' if suffix == 'B' else 'Trung'} — chỉ dùng miền Nam")
        expected = "nam" if suffix == "N" else "khong_ghi"
        if self.region != expected:
            raise ValueError(f"{self.id}: region phải là '{expected}' theo hậu tố mã")
        return self

    @property
    def video_url(self) -> str:
        return f"{QIPEDC_BASE}/videos/{self.id}.mp4"

    @property
    def filename(self) -> str:
        return f"{self.id}.mp4"


GlossGroup = Literal["vsl", "asl_extra"]


class GlossEntry(BaseModel):
    """Một lớp gloss.

    group = "vsl": từ VSL miền Nam, BẮT BUỘC có video tham chiếu QIPEDC (`qipedc`, kiểm tra mã vùng miền).
    group = "asl_extra": ký hiệu NGOÀI VSL (hiện có "ILY" của ASL), KHÔNG có mã QIPEDC; không đi qua kiểm tra
    mã vùng miền (QIPEDC là từ điển VSL), nguồn video ghi ở docs/data_sources.md.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: int = Field(ge=0)
    gloss: str = Field(min_length=1)
    slug: str = Field(pattern=r"^[a-z0-9_]+$")  # tên thư mục an toàn (ASCII)
    category: str
    group: GlossGroup = "vsl"
    number: int | None = Field(default=None, ge=0, le=10)   # gloss số đếm: chữ số cũng được chấp nhận trong câu
    accepted: list[str] = Field(default_factory=list)      # cách viết khác được chấp nhận trong câu (ngoài gloss)
    forbidden: list[str] = Field(default_factory=list)     # khái niệm khác LLM hay suy diễn sang: cấm trong câu
    qipedc: QipedcRef | None = None

    @model_validator(mode="after")
    def _reference_matches_group(self) -> "GlossEntry":
        if self.group == "vsl" and self.qipedc is None:
            raise ValueError(f"{self.gloss}: gloss VSL phải có video tham chiếu QIPEDC")
        if self.group == "asl_extra" and self.qipedc is not None:
            raise ValueError(f"{self.gloss}: gloss asl_extra không thuộc VSL, không gắn mã QIPEDC")
        return self


class Vocabulary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    note: str = ""
    forbidden_global: list[str] = Field(default_factory=list)   # cấm trong mọi câu, trừ khi là gloss đầu vào
    glosses: list[GlossEntry]

    def model_post_init(self, _ctx: object) -> None:
        ids = [g.id for g in self.glosses]
        if ids != list(range(len(ids))):
            raise ValueError("gloss id phải liên tục 0..N-1 theo đúng thứ tự")
        for attr in ("gloss", "slug", "qipedc.id"):
            values = ([g.qipedc.id for g in self.glosses if g.qipedc] if attr == "qipedc.id"
                      else [getattr(g, attr) for g in self.glosses])
            if len(set(values)) != len(values):
                raise ValueError(f"{attr} bị trùng trong từ điển")

    @property
    def labels(self) -> list[str]:
        return [g.gloss for g in self.glosses]

    @property
    def with_qipedc(self) -> list[GlossEntry]:
        """Các gloss có video tham chiếu QIPEDC (mọi gloss VSL; không gồm asl_extra)."""
        return [g for g in self.glosses if g.qipedc is not None]

    def in_group(self, group: GlossGroup) -> list[GlossEntry]:
        return [g for g in self.glosses if g.group == group]

    def find(self, key: str) -> GlossEntry:
        """Tìm theo gloss (có dấu) hoặc slug. Ném KeyError nếu không có."""
        k = normalize_text(key)
        folded = match_key(key)
        for g in self.glosses:
            if normalize_text(g.gloss) == k or g.slug == k or match_key(g.gloss) == folded:
                return g
        raise KeyError(f"'{key}' không có trong từ điển")

    def __contains__(self, gloss: object) -> bool:
        return isinstance(gloss, str) and match_key(gloss) in {match_key(g.gloss) for g in self.glosses}

    def __len__(self) -> int:
        return len(self.glosses)


def normalize_text(s: str) -> str:
    """NFC + lower + bỏ khoảng trắng thừa: tránh lệch do cách gõ dấu (NFD/NFC)."""
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


# dấu thanh (huyền, sắc, ngã, hỏi, nặng) ở dạng tổ hợp NFD
_TONE_MARKS = frozenset("̣̀́̃̉")


def fold_tone(word: str) -> str:
    """Bỏ khác biệt vị trí dấu thanh trong một âm tiết: "khỏe" == "khoẻ", "hòa" == "hoà", "thủy" == "thuỷ".

    Tách dấu thanh ra, giữ các dấu khác (mũ, trăng, móc) tại chỗ, rồi đặt dấu thanh cuối âm tiết.
    Kết quả chỉ dùng để SO SÁNH, không để hiển thị.
    """
    d = unicodedata.normalize("NFD", word.lower())
    tones = "".join(c for c in d if c in _TONE_MARKS)
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in _TONE_MARKS)) + tones


def match_key(s: str) -> str:
    """Khóa so khớp: chữ thường, NFC, bỏ khoảng trắng thừa, không phân biệt vị trí dấu thanh."""
    return " ".join(fold_tone(w) for w in normalize_text(s).split())


@lru_cache(maxsize=4)
def load_vocab(path: Path = VOCAB_PATH) -> Vocabulary:
    return Vocabulary.model_validate(json.loads(path.read_text(encoding="utf-8")))
