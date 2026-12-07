"""Dùng chung cho các script thí nghiệm GĐ7.

Quy tắc: số liệu thí nghiệm phải đến từ LLM thật. Khi MOCK_LLM=true, script TỪ CHỐI chạy, trừ khi có cờ
--allow-mock (chỉ để thử pipeline). Khi đó kết quả được đánh dấu rõ: llm_backend="mock", tên file có
hậu tố _MOCK và có dòng cảnh báo trong báo cáo.
"""

from __future__ import annotations

import argparse
import json
import platform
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


def add_common_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--allow-mock", action="store_true",
                    help="cho phép chạy khi MOCK_LLM=true (kết quả bị đánh dấu MOCK, không dùng để kết luận)")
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
