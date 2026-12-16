"""Thí nghiệm A: ảnh hưởng của retry và mức xác thực tới tỷ lệ câu hợp lệ, độ trễ, chi phí.

    python -m experiments.exp_a_retry --plan          # số lần gọi và token ước lượng, không gọi LLM
    python -m experiments.exp_a_retry                 # cần MOCK_LLM=false
    python -m experiments.exp_a_retry --resume experiments/results/exp_a_retry_<...>_raw.jsonl
    python -m experiments.exp_a_retry --allow-mock    # chỉ thử pipeline, kết quả đánh dấu MOCK

8 ô = 4 cách retry x 2 mức xác thực:
- no_retry: không retry | retry1: 1 lần | retry3: 3 lần, gửi lại y nguyên | retry3_err: 3 lần, kèm đầu ra sai + thông báo lỗi;
- VALIDATION_LEVEL: format (chỉ JSON/kiểu/trường/đúng chuỗi gloss) | format+semantic (thêm: câu đủ gloss, không suy diễn).

Bộ câu: experiments/sequences/gloss_sequences_v1.json (cố định). Câu 1 gloss không gọi LLM nên không tính. Mọi ô chạy trên
CÙNG các câu. Thứ tự: xáo câu, trong mỗi câu xáo thứ tự 8 ô (có seed), để giờ cao điểm của endpoint không dồn vào một ô.
Cache ghép câu tắt.

Đo chung một thước cho cả hai mức xác thực: mọi câu cuối cùng đều được chấm lại bằng format+semantic.
- valid_strict: câu do LLM viết và ĐẠT format+semantic (chỉ số chính);
- leaked: câu qua được mức xác thực của ô đó nhưng KHÔNG đạt format+semantic (chỉ có thể > 0 ở mức format);
- fallback: hết lượt retry hoặc lỗi gọi, câu nối gloss theo luật.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from backend.compose.cache import TranslationCache
from backend.compose.composer import ComposeResult, SentenceComposer
from backend.compose.prompt import first_messages
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient, estimate_tokens
from backend.schemas.translation import SignTranslation
from backend.validation_log import ValidationLogger
from experiments.common import (
    GuardedClient,
    StopExperiment,
    add_common_args,
    append_jsonl,
    guard_backend,
    mcnemar_p,
    pct,
    rate,
    read_jsonl,
    result_path,
    write_results,
)
from experiments.gloss_sequences import items, load

NAME = "exp_a_retry"
CONDITIONS: dict[str, tuple[int, bool]] = {      # tên -> (max_retries, gửi kèm thông báo lỗi)
    "no_retry": (0, False),
    "retry1": (1, False),
    "retry3": (3, False),
    "retry3_err": (3, True),
}
LEVELS = ("format", "format+semantic")
PAIRS = (("no_retry", "retry1"), ("retry1", "retry3"), ("retry3", "retry3_err"))    # so sánh theo cặp trên cùng câu
ORDER_SEED = 7001


def strict_ok(res: ComposeResult, seq: list[tuple[str, float]], below: float) -> bool:
    """Câu cuối có đạt format+semantic không, bất kể ô đó dùng mức nào."""
    try:
        SignTranslation.model_validate(res.translation.model_dump(),
                                       context={"input": seq, "uncertain_below": below, "semantic": True})
    except ValidationError:
        return False
    return True


def jobs(rows: list[dict[str, Any]], repeats: int, seed: int = ORDER_SEED) -> list[tuple[str, str, str, int]]:
    """(mã câu, cách retry, mức xác thực, lần lặp) theo thứ tự chạy."""
    rng = random.Random(seed)
    cells = [(c, lv) for c in CONDITIONS for lv in LEVELS]
    out = []
    for rep in range(repeats):
        order = [r["id"] for r in rows]
        rng.shuffle(order)
        for sid in order:
            rng.shuffle(cells)
            out += [(sid, c, lv, rep) for c, lv in cells]
    return out


def plan(rows: list[dict[str, Any]], repeats: int, settings: Settings) -> dict[str, Any]:
    per_seq = [sum(estimate_tokens(m["content"]) for m in first_messages(items(r), settings.compose_uncertain_below))
               for r in rows]
    lo = len(rows) * repeats * len(CONDITIONS) * len(LEVELS)
    hi = len(rows) * repeats * len(LEVELS) * sum(1 + n for n, _ in CONDITIONS.values())
    mean_in = sum(per_seq) / len(per_seq)
    return {"sentences": len(rows), "cells": len(CONDITIONS) * len(LEVELS), "repeats": repeats, "calls_min": lo,
            "calls_max": hi, "input_tokens_per_call_est": round(mean_in), "input_tokens_min_est": round(lo * mean_in),
            "input_tokens_max_est": round(hi * mean_in)}


def guarded_model(settings: Settings, client: Any) -> str:
    return str(client.model) if client is not None else ("mock" if settings.mock_llm else str(settings.openai_model))


def run(settings: Settings, meta: dict[str, Any], rows: list[dict[str, Any]], repeats: int, raw_path: Path,
        max_calls: int, client: Any = None) -> dict[str, Any]:
    by_id = {r["id"]: r for r in rows}
    done = read_jsonl(raw_path) if raw_path.exists() else []
    if {d["model"] for d in done} - {guarded_model(settings, client)}:
        raise SystemExit("--resume: file cũ chạy bằng model khác, không trộn")
    seen = {(d["id"], d["condition"], d["level"], d["repeat"]) for d in done}
    guarded = GuardedClient(client or LLMClient.from_settings(settings), max_calls)
    log_path = raw_path.with_name(raw_path.name.replace("_raw.jsonl", "_errors.jsonl"))
    comps = {}
    for c, (n, with_err) in CONDITIONS.items():
        for lv in LEVELS:
            comps[(c, lv)] = SentenceComposer(guarded, settings, cache=TranslationCache(0), max_retries=n,      # type: ignore[arg-type]
                                              retry_with_error=with_err, validation_level=lv,   # type: ignore[arg-type]
                                              logger=ValidationLogger(log_path, stage=f"{NAME}/{c}/{lv}"))
    stopped = None
    todo = [j for j in jobs(rows, repeats) if j not in seen]
    for i, (sid, c, lv, rep) in enumerate(todo):
        seq = items(by_id[sid])
        try:
            r = comps[(c, lv)].compose(seq)
        except StopExperiment as e:             # câu đang dở không được ghi, chạy --resume sẽ làm lại
            stopped = str(e)
            break
        ok = strict_ok(r, seq, settings.compose_uncertain_below)
        row = {"id": sid, "condition": c, "level": lv, "repeat": rep, "source": r.source, "first_pass_ok": r.first_pass_ok,
               "valid_strict": r.source == "llm" and ok, "leaked": r.source == "llm" and not ok, "attempts": r.attempts,
               "errors": r.error_counts(), "error_types": [t for _, t, _, _ in r.errors], "tokens_in": r.input_tokens,
               "tokens_out": r.output_tokens, "cost_usd": r.cost_usd, "latency_ms": round(r.latency_ms, 1), "model": r.model}
        append_jsonl(raw_path, row)
        done.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)} câu, {guarded.calls} lần gọi", flush=True)
    if stopped:
        print(f"DỪNG SỚM: {stopped}\nChạy tiếp: thêm --resume {raw_path}", flush=True)
    return {"plan": plan(rows, repeats, settings), "complete": stopped is None, "stopped": stopped,
            "order_seed": ORDER_SEED, "cells": aggregate(done), "pairs": paired(done)}


def aggregate(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for lv in LEVELS:
        for c, (n_retry, with_err) in CONDITIONS.items():
            rs = [d for d in done if d["condition"] == c and d["level"] == lv]
            if not rs:
                continue
            n, lat = len(rs), [d["latency_ms"] for d in rs]
            out.append({
                "condition": c, "level": lv, "max_retries": n_retry, "retry_with_error": with_err, "n": n,
                "valid_strict": rate(sum(d["valid_strict"] for d in rs), n),
                "leaked": rate(sum(d["leaked"] for d in rs), n),
                "first_pass": rate(sum(bool(d["first_pass_ok"]) for d in rs), n),
                "fallback": rate(sum(d["source"] == "fallback" for d in rs), n),
                "mean_attempts": sum(d["attempts"] for d in rs) / n,
                "errors": {k: sum(d["errors"][k] for d in rs) for k in ("format", "semantic", "call")},
                "error_types": dict(Counter(t for d in rs for t in d["error_types"]).most_common()),
                "tokens_in": sum(d["tokens_in"] for d in rs), "tokens_out": sum(d["tokens_out"] for d in rs),
                "cost_usd": sum(d["cost_usd"] for d in rs),
                "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95)})
    return out


def paired(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """So hai cách retry trên cùng câu, cùng mức xác thực (McNemar chính xác trên valid_strict)."""
    val = {(d["level"], d["condition"], d["id"], d["repeat"]): d["valid_strict"] for d in done}
    out = []
    for lv in LEVELS:
        for a, b in PAIRS:
            both = [(v, val[(lv, b, i, r)]) for (x, c, i, r), v in val.items()
                    if x == lv and c == a and (lv, b, i, r) in val]
            only_a, only_b = sum(x and not y for x, y in both), sum(y and not x for x, y in both)
            out.append({"level": lv, "a": a, "b": b, "n": len(both), "only_a": only_a, "only_b": only_b,
                        "p_mcnemar": mcnemar_p(only_a, only_b)})
    return out


def main(argv: list[str] | None = None) -> int:
    from experiments.report import markdown_a

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N câu đầu (chạy thử)")
    ap.add_argument("--repeats", type=int, default=1, help="số lần lặp mỗi câu mỗi ô")
    ap.add_argument("--resume", type=Path, default=None, help="file _raw.jsonl của lần chạy bị dừng")
    ap.add_argument("--faults", default=None, help="(chỉ với mock) kịch bản lỗi, ví dụ bad_json,reinterpret,ok")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # thông báo từ chối (SystemExit) in ra stderr
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    data = load()
    rows = [r for r in data["sequences"] if r["n"] >= 2][: args.limit]
    p = plan(rows, args.repeats, settings)
    if args.plan:
        print(p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    meta.update(validation_level="theo từng ô", sequences=f"v{data['version']} seed {data['seed']}")
    if args.faults is not None and settings.mock_llm:
        settings = settings.model_copy(update={"llm_mock_faults": args.faults})
    raw = args.resume or result_path(args.out, meta, "jsonl").with_name(result_path(args.out, meta, "x").stem + "_raw.jsonl")
    if args.resume and ("_MOCK" in raw.name) != settings.mock_llm:
        raise SystemExit("--resume: không trộn kết quả mock với kết quả LLM thật")
    payload = run(settings, meta, rows, args.repeats, raw, args.max_calls or p["calls_max"])
    jp, mp = write_results(args.out, meta, {**payload, "raw": raw.name}, markdown_a(payload))
    if meta["warning"]:
        print(meta["warning"])
    print(markdown_a(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
