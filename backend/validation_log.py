"""Log lỗi xác thực có cấu trúc (JSON lines) — dùng chung cho mọi bước pipeline.

Mỗi dòng là một lỗi:
    {"ts": "...", "stage": "keypoint", "version": "v1", "attempt": null,
     "error_type": "too_short", "field": "left_hand", "message": "...",
     "raw_output": {...}, "suppressed": 0}
Bước ghép câu thêm các trường cố định (`context`): llm_backend (mock|real), model, prompt_version,
validation_level; và `category` (format|semantic|call) cho từng lỗi.

- Lỗi Pydantic được tách thành từng dòng theo từng trường bị lỗi.
- Chống ngập log: với bước chạy theo frame (30 lần/giây), có thể đặt
  min_interval_s để mỗi cặp (error_type, field) chỉ ghi tối đa 1 dòng
  mỗi khoảng thời gian; số lần bị gộp ghi vào "suppressed".
  Bộ đếm (counts) vẫn đếm đủ mọi lỗi để tính tỷ lệ chính xác.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import ValidationError

MAX_RAW_CHARS = 2000  # cắt bớt đầu ra gốc quá dài trước khi ghi log


def _jsonable(value: Any) -> Any:
    try:
        text = json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        text = json.dumps(repr(value), ensure_ascii=False)
    if len(text) > MAX_RAW_CHARS:
        return text[:MAX_RAW_CHARS] + "…(truncated)"
    return json.loads(text)


_PATH_LOCKS: dict[str, threading.Lock] = {}
_PATH_LOCKS_GUARD = threading.Lock()


def _path_lock(path: Path) -> threading.Lock:
    """Một khóa cho mỗi file log: nhiều logger (vd. stable và canary ở GĐ6) ghi cùng file không chen dòng."""
    key = str(path.resolve()).lower()
    with _PATH_LOCKS_GUARD:
        return _PATH_LOCKS.setdefault(key, threading.Lock())


class ValidationLogger:
    def __init__(
        self,
        path: Path | str,
        stage: str,
        version: str = "v1",
        min_interval_s: float = 0.0,
        context: dict[str, Any] | None = None,
    ) -> None:
        self.path = Path(path)
        self.stage = stage
        self.version = version
        self.context = dict(context or {})      # trường cố định ghi vào mọi dòng (vd. llm_backend, model)
        self.min_interval_s = min_interval_s
        self.counts: Counter[tuple[str, str]] = Counter()
        self._last_write: dict[tuple[str, str], float] = {}
        self._suppressed: Counter[tuple[str, str]] = Counter()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _path_lock(self.path)

    # ---- API ---------------------------------------------------------------
    def log_validation_error(
        self, err: ValidationError, raw_output: Any = None, attempt: int | None = None
    ) -> None:
        for e in err.errors(include_url=False):
            field = ".".join(str(p) for p in e.get("loc", ())) or "__root__"
            self.log(e.get("type", "validation_error"), field, e.get("msg", ""), raw_output, attempt)

    def log(
        self,
        error_type: str,
        field: str,
        message: str,
        raw_output: Any = None,
        attempt: int | None = None,
        category: str | None = None,
    ) -> None:
        key = (error_type, field)
        now = time.monotonic()
        with self._lock:
            self.counts[key] += 1
            last = self._last_write.get(key)
            if self.min_interval_s > 0 and last is not None and now - last < self.min_interval_s:
                self._suppressed[key] += 1
                return
            record = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "stage": self.stage,
                "version": self.version,
                **self.context,
                "attempt": attempt,
                **({"category": category} if category is not None else {}),
                "error_type": error_type,
                "field": field,
                "message": message,
                "raw_output": _jsonable(raw_output),
                "suppressed": self._suppressed.pop(key, 0),
            }
            self._last_write[key] = now
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @property
    def total(self) -> int:
        return sum(self.counts.values())
