"""Thí nghiệm A: ảnh hưởng của retry và mức xác thực tới tỷ lệ câu hợp lệ, độ trễ, chi phí.

    python -m experiments.exp_a_retry --plan          # số lần gọi và token ước lượng, không gọi LLM
    python -m experiments.exp_a_retry --pilot --budget-usd 1         # chạy thử 8 câu ngoài bộ đánh giá
    python -m experiments.exp_a_retry --budget-usd 7  # cần MOCK_LLM=false. Bị dừng thì chạy lại cùng lệnh để tiếp tục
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
- fallback: hết lượt retry, câu nối gloss theo luật.
Lỗi mạng hoặc quá tải không phải điều cần đo: script chờ rồi gọi lại, hết lượt chờ thì dừng để chạy tiếp sau.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from typing import Any

from pydantic import ValidationError

from backend.compose.cache import TranslationCache
from backend.compose.composer import ComposeResult, SentenceComposer
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient
from backend.schemas.translation import SignTranslation
from backend.validation_log import ValidationLogger
from experiments.common import (
    GuardedClient,
    RunFiles,
    StopExperiment,
    add_common_args,
    append_jsonl,
    guard_backend,
    guard_budget,
    holm,
    mcnemar_p,
    pct,
    print_plan,
    rate,
    read_jsonl,
    rpm_of,
    write_results,
)
from experiments.gloss_sequences import GATE_PATH, PATH, items, load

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
PILOT_N = 8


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


def plan(rows: list[dict[str, Any]], repeats: int) -> dict[str, Any]:
    from experiments.estimate import FIRST_FAIL, retry_calls

    per_level = len(rows) * repeats * len(LEVELS)
    return {"sentences": len(rows), "cells": len(CONDITIONS) * len(LEVELS), "repeats": repeats,
            "calls_min": per_level * len(CONDITIONS),
            "calls_expected": round(per_level * sum(retry_calls(FIRST_FAIL, n) for n, _ in CONDITIONS.values())),
            "calls_max": per_level * sum(1 + n for n, _ in CONDITIONS.values())}


def run(settings: Settings, rows: list[dict[str, Any]], repeats: int, files: RunFiles, client: GuardedClient) -> dict[str, Any]:
    by_id = {r["id"]: r for r in rows}
    done = read_jsonl(files.raw) if files.raw.exists() else []
    seen = {(d["id"], d["condition"], d["level"], d["repeat"]) for d in done}
    comps = {}
    for c, (n, with_err) in CONDITIONS.items():
        for lv in LEVELS:
            comps[(c, lv)] = SentenceComposer(client, settings, cache=TranslationCache(0), max_retries=n,      # type: ignore[arg-type]
                                              retry_with_error=with_err, validation_level=lv,   # type: ignore[arg-type]
                                              logger=ValidationLogger(files.errors, stage=f"{NAME}/{c}/{lv}"))
    stopped = None
    todo = [j for j in jobs(rows, repeats) if j not in seen]
    for i, (sid, c, lv, rep) in enumerate(todo):
        seq = items(by_id[sid])
        waited = client.waited_s
        try:
            r = comps[(c, lv)].compose(seq)
        except StopExperiment as e:             # câu đang dở không được ghi, lần chạy tiếp sẽ làm lại
            stopped = str(e)
            break
        ok = strict_ok(r, seq, settings.compose_uncertain_below)
        row = {"id": sid, "condition": c, "level": lv, "repeat": rep, "source": r.source, "first_pass_ok": r.first_pass_ok,
               "valid_strict": r.source == "llm" and ok, "leaked": r.source == "llm" and not ok, "attempts": r.attempts,
               "errors": r.error_counts(), "error_types": [t for _, t, _, _ in r.errors], "tokens_in": r.input_tokens,
               "tokens_out": r.output_tokens, "cost_usd": r.cost_usd, "model": r.model,
               "latency_ms": round(r.latency_ms - 1000 * (client.waited_s - waited), 1)}       # không tính thời gian xếp lượt / chờ lỗi mạng
        append_jsonl(files.raw, row)
        done.append(row)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(todo)} câu, {client.calls} lần gọi, đã chi {client.spent_total:.3f} USD", flush=True)
    if stopped:
        print(f"DỪNG SỚM: {stopped}\nChạy lại cùng lệnh để tiếp tục.", flush=True)
    files.finish(stopped is None, stopped, client)
    return {"plan": plan(rows, repeats), "complete": stopped is None, "stopped": stopped, "spending": files.spending(),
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
    for r, p in zip(out, holm([r["p_mcnemar"] for r in out])):
        r["p_holm"] = p
    return out


def main(argv: list[str] | None = None) -> int:
    from experiments.report import markdown_a

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N câu đầu")
    ap.add_argument("--pilot", action="store_true",
                    help=f"chạy thử {PILOT_N} câu NGOÀI bộ đánh giá để đo token, độ trễ và lỗi cấu hình; không dùng làm kết quả")
    ap.add_argument("--repeats", type=int, default=1, help="số lần lặp mỗi câu mỗi ô")
    ap.add_argument("--faults", default=None, help="(chỉ với mock) kịch bản lỗi, ví dụ bad_json,reinterpret,ok")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):        # thông báo từ chối (SystemExit) in ra stderr
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    data = load(GATE_PATH if args.pilot else PATH)
    rows = [r for r in data["sequences"] if r["n"] >= 2]
    rows = rows[-PILOT_N:] if args.pilot else rows[: args.limit]        # cuối bộ v2: cổng chỉ dùng phần đầu
    p = plan(rows, args.repeats)
    if args.plan:
        print_plan(settings, p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    guard_budget(settings, args.budget_usd, NAME)
    meta.update(validation_level="theo từng ô", sequences=f"v{data['version']} seed {data['seed']}", pilot=args.pilot)
    if args.faults is not None and settings.mock_llm:
        settings = settings.model_copy(update={"llm_mock_faults": args.faults})
    files = RunFiles(args.out, meta, {"model": meta["model"], "prompt": meta["prompt_version"], "sequences": meta["sequences"],
                                      "limit": args.limit, "repeats": args.repeats, "order_seed": ORDER_SEED, "faults": args.faults,
                                      "temperature": meta["temperature"], "reasoning_effort": meta["reasoning_effort"],
                                      "max_tokens": meta["max_tokens"]}, args.fresh)
    client = GuardedClient(LLMClient.from_settings(settings), args.max_calls or p["calls_max"], budget_usd=args.budget_usd,
                           ledger=files.ledger, rpm=rpm_of(settings, args))
    payload = run(settings, rows, args.repeats, files, client)
    jp, mp = write_results(args.out, meta, {**payload, "raw": files.raw.name}, markdown_a(payload), files.stem)
    if meta["warning"]:
        print(meta["warning"])
    print(markdown_a(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
