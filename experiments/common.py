"""Dùng chung cho các script thí nghiệm GĐ7.

Quy tắc: số liệu thí nghiệm phải đến từ LLM thật. Khi MOCK_LLM=true, script TỪ CHỐI chạy, trừ khi có cờ
--allow-mock (chỉ để thử pipeline). Khi đó kết quả được đánh dấu rõ: llm_backend="mock", tên file có
hậu tố _MOCK và có dòng cảnh báo trong báo cáo.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.compose.prompt import PROMPT_VERSION
from backend.config import ROOT, Settings

RESULTS_DIR = ROOT / "experiments" / "results"
MOCK_WARNING = ("CẢNH BÁO: chạy với MOCK_LLM=true (--allow-mock). Số liệu KHÔNG phải của LLM thật, "
                "chỉ để kiểm thử pipeline, không dùng để kết luận.")


class MockNotAllowed(SystemExit):
    pass


class StopExperiment(RuntimeError):
    """Dừng giữa chừng để không tốn token vô ích (hết hạn mức gọi, endpoint lỗi liên tục). Phần đã xong được giữ."""


class GuardedClient:
    """Bọc LLMClient: đếm số lần gọi, dừng khi quá `max_calls` hoặc `max_errors` lần gọi lỗi liên tiếp.

    raise_on_stop=False (thí nghiệm C, chạy trong máy chủ live): không ném StopExperiment mà đặt `stopped`, để công cụ
    dừng lưu lượng; các lần gọi sau đó trả LLMError và vòng đó bị đánh dấu hủy."""

    def __init__(self, inner: Any, max_calls: int, max_errors: int = 5, raise_on_stop: bool = True) -> None:
        self.inner, self.max_calls, self.max_errors, self.raise_on_stop = inner, max_calls, max_errors, raise_on_stop
        self.calls = 0
        self._errors = 0
        self.stopped: str | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:            # backend, backend_kind, model, price, settings
        return getattr(self.inner, name)

    def _stop(self, reason: str) -> None:
        self.stopped = reason
        if self.raise_on_stop:
            raise StopExperiment(reason)

    def complete(self, *args: Any, **kwargs: Any) -> Any:
        from backend.llm.client import LLMError

        with self._lock:
            if self.stopped is None and self.calls >= self.max_calls:
                self._stop(f"đã dùng hết hạn mức {self.max_calls} lần gọi LLM (--max-calls)")
            if self.stopped is not None:
                raise StopExperiment(self.stopped) if self.raise_on_stop else LLMError("budget", self.stopped)
            self.calls += 1
        try:
            res = self.inner.complete(*args, **kwargs)
        except LLMError as e:
            with self._lock:
                self._errors += 1
                if self._errors >= self.max_errors:
                    self._stop(f"{self._errors} lần gọi LLM lỗi liên tiếp ({e})")
            raise
        with self._lock:
            self._errors = 0
        return res


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Khoảng tin cậy 95% Wilson của tỷ lệ k/n."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else c - h, 1.0 if k == n else c + h)


def rate(k: int, n: int) -> dict[str, Any]:
    ci = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": list(ci) if ci else None}


def mcnemar_p(b: int, c: int) -> float:
    """McNemar chính xác (hai phía) cho cặp kết quả trên CÙNG câu: b, c = số câu chỉ một bên đúng."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--allow-mock", action="store_true",
                    help="cho phép chạy khi MOCK_LLM=true (kết quả bị đánh dấu MOCK, không dùng để kết luận)")
    ap.add_argument("--plan", action="store_true", help="chỉ in kế hoạch và ước lượng số lần gọi, token; không gọi LLM")
    ap.add_argument("--max-calls", type=int, default=None, help="hạn mức số lần gọi LLM của lần chạy này")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR, help="thư mục ghi kết quả")


def guard_backend(settings: Settings, allow_mock: bool, experiment: str) -> dict[str, Any]:
    """Từ chối chạy khi đang ở chế độ mock mà không có --allow-mock. Trả về nhãn chạy để ghi vào kết quả."""
    if settings.mock_llm and not allow_mock:
        raise MockNotAllowed(
            f"[{experiment}] Từ chối chạy: MOCK_LLM=true nên kết quả sẽ không phải của LLM thật.\n"
            "  - Muốn đo thật: đặt MOCK_LLM=false trong .env (đã chạy python -m backend.llm_ping thành công).\n"
            "  - Chỉ thử pipeline: thêm --allow-mock (kết quả bị đánh dấu MOCK).")
    mock = settings.mock_llm
    return {
        "experiment": experiment,
        "llm_backend": "mock" if mock else "real",
        "model": "mock" if mock else str(settings.openai_model),
        "prompt_version": PROMPT_VERSION,
        "validation_level": settings.validation_level,
        "temperature": settings.llm_temperature,
        "allow_mock": allow_mock,
        "warning": MOCK_WARNING if mock else None,
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }


def result_path(out_dir: Path, meta: dict[str, Any], ext: str) -> Path:
    stamp = meta["started_at"].replace(":", "").replace("-", "")[:15]
    suffix = "_MOCK" if meta["llm_backend"] == "mock" else ""
    return out_dir / f"{meta['experiment']}_{stamp}{suffix}.{ext}"


def write_results(out_dir: Path, meta: dict[str, Any], payload: dict[str, Any], markdown: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = result_path(out_dir, meta, "json"), result_path(out_dir, meta, "md")
    jp.write_text(json.dumps({"meta": meta, **payload}, ensure_ascii=False, indent=2), encoding="utf-8")
    head = [f"# {meta['experiment']}", ""]
    if meta["warning"]:
        head += [f"> **{meta['warning']}**", ""]
    head += [f"llm_backend: `{meta['llm_backend']}` · model: `{meta['model']}` · prompt: `{meta['prompt_version']}` · "
             f"xác thực: `{meta['validation_level']}` · bắt đầu: {meta['started_at']}", ""]
    mp.write_text("\n".join(head) + markdown + "\n", encoding="utf-8")
    return jp, mp
