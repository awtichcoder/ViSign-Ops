"""Thử ghép câu từ dòng lệnh.

    python -m backend.compose "chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55"
    python -m backend.compose --mock --faults bad_json,ok "bạn:0.9|hiểu:0.8"   # xem retry
    python -m backend.compose --mock "vui mừng:0.9"                            # 1 gloss: không gọi LLM

Chế độ (mock hay endpoint thật) theo MOCK_LLM trong .env; --mock ép dùng mock.
"""

from __future__ import annotations

import argparse
import json
import sys

from backend.compose.composer import SentenceComposer
from backend.compose.prompt import parse_input
from backend.config import get_settings
from backend.schemas.translation import error_category


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("glosses", help='"gloss:độ_tin_cậy|gloss:độ_tin_cậy|..."')
    ap.add_argument("--mock", action="store_true", help="ép MOCK_LLM=true")
    ap.add_argument("--faults", default=None, help="kịch bản lỗi cho mock, ví dụ bad_json,ok")
    ap.add_argument("--retries", type=int, default=None)
    ap.add_argument("--no-error-feedback", action="store_true", help="retry không kèm thông báo lỗi")
    ap.add_argument("--level", choices=["format", "format+semantic"], default=None,
                    help="mức xác thực (mặc định theo VALIDATION_LEVEL)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    changes: dict[str, object] = {}
    if args.mock or args.faults is not None:
        changes["mock_llm"] = True
    if args.faults is not None:
        changes["llm_mock_faults"] = args.faults
    settings = get_settings().model_copy(update=changes)
    composer = SentenceComposer.from_settings(settings, max_retries=args.retries,
                                              retry_with_error=False if args.no_error_feedback else None,
                                              validation_level=args.level)
    res = composer.compose(parse_input(args.glosses))
    print(json.dumps(res.translation.model_dump(), ensure_ascii=False))
    print(f"llm_backend: {res.llm_backend} | model: {res.model} | prompt: {res.prompt_version} "
          f"| xác thực: {res.validation_level}")
    print(f"nguồn: {res.source} | lần gọi LLM: {res.attempts} "
          f"| đạt lần đầu: {res.first_pass_ok} | token vào/ra: {res.input_tokens}/{res.output_tokens}"
          f"{' (ước tính)' if any(c.tokens_estimated for c in res.calls) else ''} | chi phí: ${res.cost_usd:.6f} "
          f"| {res.latency_ms:.0f} ms")
    for attempt, typ, fld, msg in res.errors:
        print(f"  lần {attempt}: [{error_category(typ)}] {typ} @ {fld}: {msg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
