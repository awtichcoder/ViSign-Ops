"""Thí nghiệm A: ảnh hưởng của retry tới tỷ lệ đầu ra hợp lệ, độ trễ và chi phí.

Bốn điều kiện: không retry | 1 retry | 3 retry không kèm lỗi | 3 retry kèm thông báo lỗi.
Cùng một tập chuỗi gloss (cố định theo seed) cho cả bốn điều kiện; tắt cache để mọi câu đều gọi LLM.

    python -m experiments.exp_a_retry                 # cần MOCK_LLM=false
    python -m experiments.exp_a_retry --allow-mock    # chỉ thử pipeline, kết quả đánh dấu MOCK
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
from pathlib import Path
from typing import Any

from backend.compose.cache import TranslationCache
from backend.compose.composer import SentenceComposer
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient
from backend.validation_log import ValidationLogger
from backend.vocab import load_vocab
from experiments.common import add_common_args, guard_backend, result_path, write_results

CONDITIONS: dict[str, tuple[int, bool]] = {      # tên -> (max_retries, gửi kèm thông báo lỗi)
    "no_retry": (0, True),
    "retry1_err": (1, True),
    "retry3_noerr": (3, False),
    "retry3_err": (3, True),
}


def gloss_sequences(n: int, seed: int = 7) -> list[list[tuple[str, float]]]:
    rng = random.Random(seed)
    labels = load_vocab().labels
    out = []
    for _ in range(n):
        k = rng.randint(2, 5)
        out.append([(g, round(rng.uniform(0.45, 0.99), 2)) for g in rng.sample(labels, k)])
    return out


def pct(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def run(settings: Settings, meta: dict[str, Any], n: int, out_dir: Path) -> dict[str, Any]:
    seqs = gloss_sequences(n)
    rows: dict[str, dict[str, Any]] = {}
    log_path = result_path(out_dir, meta, "jsonl")
    for name, (retries, with_err) in CONDITIONS.items():
        client = LLMClient.from_settings(settings)            # client mới: kịch bản lỗi mock bắt đầu lại từ đầu
        logger = ValidationLogger(log_path, stage=f"exp_a/{name}")
        comp = SentenceComposer(client, settings, cache=TranslationCache(0), logger=logger,
                                max_retries=retries, retry_with_error=with_err)
        results = [comp.compose(s) for s in seqs]
        lat = [r.latency_ms for r in results]
        counts = [r.error_counts() for r in results]
        rows[name] = {
            "max_retries": retries, "retry_with_error": with_err, "n": len(results),
            "valid_rate": sum(r.source == "llm" for r in results) / len(results),
            "first_pass_rate": sum(bool(r.first_pass_ok) for r in results) / len(results),
            "fallback_rate": sum(r.source == "fallback" for r in results) / len(results),
            "mean_attempts": statistics.mean(r.attempts for r in results),
            "errors_format": sum(c["format"] for c in counts), "errors_semantic": sum(c["semantic"] for c in counts),
            "errors_call": sum(c["call"] for c in counts),
            "tokens_in": sum(r.input_tokens for r in results), "tokens_out": sum(r.output_tokens for r in results),
            "cost_usd": sum(r.cost_usd for r in results),
            "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95),
        }
    return {"n_sequences": n, "seed": 7, "mock_faults": settings.llm_mock_faults if settings.mock_llm else None,
            "conditions": rows, "error_log": log_path.name}


def markdown(payload: dict[str, Any]) -> str:
    lines = ["| điều kiện | hợp lệ | đạt lần đầu | fallback | lần gọi TB | lỗi format | lỗi semantic | lỗi gọi | "
             "token vào/ra | chi phí $ | p50/p95 ms |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in payload["conditions"].items():
        lines.append(f"| {name} | {r['valid_rate']:.1%} | {r['first_pass_rate']:.1%} | {r['fallback_rate']:.1%} | "
                     f"{r['mean_attempts']:.2f} | {r['errors_format']} | {r['errors_semantic']} | {r['errors_call']} | "
                     f"{r['tokens_in']}/{r['tokens_out']} | {r['cost_usd']:.5f} | "
                     f"{r['latency_p50_ms']:.0f}/{r['latency_p95_ms']:.0f} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--n", type=int, default=40, help="số chuỗi gloss")
    ap.add_argument("--faults", default=None, help="(chỉ với mock) kịch bản lỗi, ví dụ bad_json,reinterpret,ok")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # thông báo từ chối (SystemExit) in ra stderr
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    meta = guard_backend(settings, args.allow_mock, "exp_a_retry")
    if args.faults is not None and settings.mock_llm:
        settings = settings.model_copy(update={"llm_mock_faults": args.faults})
    payload = run(settings, meta, args.n, args.out)
    jp, mp = write_results(args.out, meta, payload, markdown(payload))
    if meta["warning"]:
        print(meta["warning"])
    print(markdown(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
