"""Bộ nhớ đệm kết quả ghép câu: cùng chuỗi gloss thì trả kết quả đã lưu, không gọi lại LLM.

Khóa = (phiên bản prompt, model, mức xác thực, chuỗi gloss, các gloss "không chắc"). Đổi prompt, đổi model, đổi mức xác thực hoặc
độ tin cậy vượt qua ngưỡng 0.6 thì là khóa khác. Chỉ lưu kết quả LLM đã qua xác thực (không lưu fallback).
Tùy chọn ghi ra file JSON (COMPOSE_CACHE_PATH) để giữ qua các lần chạy.
"""

from __future__ import annotations

import json
import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path

from pydantic import ValidationError

from backend.schemas.translation import SignTranslation
from backend.vocab import normalize_text


def cache_key(prompt_version: str, model: str, items: Sequence[tuple[str, float]], uncertain_below: float,
              validation_level: str = "format+semantic") -> str:
    glosses = [normalize_text(g) for g, _ in items]
    unsure = [i for i, (_, c) in enumerate(items) if c < uncertain_below]
    return json.dumps([prompt_version, model, validation_level, glosses, unsure], ensure_ascii=False)


class TranslationCache:
    def __init__(self, max_size: int = 512, path: Path | None = None) -> None:
        self.max_size = max_size
        self.path = path
        self.hits = self.misses = 0
        self._data: OrderedDict[str, SignTranslation] = OrderedDict()
        self._lock = threading.Lock()
        if path is not None and path.exists():
            for k, v in json.loads(path.read_text(encoding="utf-8")).items():
                try:
                    self._data[k] = SignTranslation.model_validate(v)
                except ValidationError:
                    continue            # mục cũ không còn hợp lệ (đổi từ điển/schema): bỏ

    def get(self, key: str) -> SignTranslation | None:
        with self._lock:
            hit = self._data.get(key)
            if hit is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return hit

    def put(self, key: str, value: SignTranslation) -> None:
        if self.max_size <= 0:
            return
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            while len(self._data) > self.max_size:
                self._data.popitem(last=False)
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                payload = {k: v.model_dump() for k, v in self._data.items()}
                self.path.write_text(json.dumps(payload, ensure_ascii=False, indent=0), encoding="utf-8")

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

    def __len__(self) -> int:
        return len(self._data)
