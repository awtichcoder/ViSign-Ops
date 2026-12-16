"""Thí nghiệm C: cổng phát hành + canary và rollback (A/A + 4 kịch bản), chạy lại bằng SEED MỚI.

    python -m experiments.exp_c_canary --plan
    python -m experiments.exp_c_canary                       # cần MOCK_LLM=false
    python -m experiments.exp_c_canary --resume experiments/results/exp_c_canary_<...>_raw.jsonl
    python -m experiments.exp_c_canary --allow-mock --only aa --rounds 1 --seconds 60      # chỉ thử pipeline

Vì sao seed mới: các điều kiện thêm của quy tắc rollback (sai số đo theo phiên, chênh >= 20 ms, sàn lỗi 2%, ngưỡng số
gloss mỗi frame) đã được HIỆU CHỈNH trên các vòng chạy của GĐ6. Báo cáo chỉ dùng số của script này. Seed của GĐ6 nằm trong
0-999, nên --seed-base dưới 1000 bị từ chối.

Hai phần:
1. cổng phát hành: mỗi canary được chấm offline, rồi dựng máy chủ có cổng, router 100% (tools.canary_drills.run_gate_drill);
2. rollback: BỎ cổng, cho canary lỗi vào thật để đo có rollback không, sau bao lâu, bao nhiêu phiên bị ảnh hưởng.

Với LLM thật:
- kịch bản (b) dùng LLM thật với prompt bỏ ví dụ, nên đo luôn tỷ lệ sai thật (GĐ6 giả định 40%);
- mỗi bên cần 100 câu mới xét ngưỡng theo câu, nên canary mặc định 50% thay vì 10% (10% cần khoảng 5 lần thời gian và
  lần gọi ở (b), (c)). Hệ quả: số phiên bị ảnh hưởng không so được với GĐ6 (10%);
- --max-calls (mặc định 1,5 lần số lần gọi dự kiến) là hạn mức cứng: vượt thì dừng, vòng đang dở bị bỏ, chạy tiếp bằng --resume.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from backend.config import ROOT, Settings, get_settings
from backend.llm.client import LLMClient
from experiments.common import (
    GuardedClient,
    add_common_args,
    append_jsonl,
    guard_backend,
    read_jsonl,
    result_path,
    write_results,
)

NAME = "exp_c_canary"
SEED_BASE = 7000
REAL_TITLES = {"prompt_noex": "(b) prompt bỏ ví dụ"}        # LLM thật: không còn giả định 40% của mock
CALIBRATION_SEEDS = range(1000)                  # mọi vòng của GĐ6 nằm trong khoảng này
REAL = {"canary_percent": 50.0, "aa": 900.0, "max": 1200.0}
MOCK = {"canary_percent": 10.0, "aa": 360.0, "max": 480.0}
SENTENCES_PER_S = 0.7           # câu gọi LLM mỗi giây của 8 phiên song song (đo ở GĐ6: 0,6-0,7)
MIN_SESSIONS_S = 110.0          # (a), (d) không chờ đủ câu: chỉ chờ đủ phiên và frame


def plan(keys: list[str], rounds: int, mode: dict[str, float], gate: bool) -> dict[str, Any]:
    """Ước lượng thô từ tải đo ở GĐ6. Cận trên: mọi kịch bản chạy hết giờ (không rollback sớm). (c): mỗi câu canary
    tốn 4 lần gọi. Dự kiến: (b), (c) rollback khi bên ít câu hơn đủ 100 câu; (a), (d) khi đủ phiên và frame."""
    share = mode["canary_percent"] / 100
    to_100 = min(100 / (SENTENCES_PER_S * max(0.01, min(share, 1 - share))), mode["max"])
    total = {"upper": [0.0, 0.0], "expected": [0.0, 0.0]}
    for k in keys:
        per = 1 + (3 * share if k == "schema_broken" else share if k == "prompt_noex" else 0)
        full = mode["aa"] if k == "aa" else mode["max"]
        early = full if k == "aa" else min(full, 20 + (to_100 if k in ("prompt_noex", "schema_broken") else MIN_SESSIONS_S))
        for name, dur in (("upper", full), ("expected", early)):
            total[name][0] += rounds * dur * SENTENCES_PER_S * per
            total[name][1] += rounds * dur
    extra = (216 * sum(k in ("prompt_noex", "schema_broken") for k in keys) + 25 * len(keys), 150 * len(keys)) if gate else (0, 0)
    return {"scenarios": keys, "rounds": rounds, "canary_percent": mode["canary_percent"],
            **{f"calls_{n}_est": round(c + extra[0]) for n, (c, _) in total.items()},
            **{f"minutes_{n}_est": round((s + extra[1]) / 60) for n, (_, s) in total.items()}}


def check_seed(seed_base: int) -> None:
    if seed_base in CALIBRATION_SEEDS:
        raise SystemExit(f"--seed-base {seed_base}: seed 0-999 đã dùng để hiệu chỉnh ở GĐ6, số liệu đánh giá phải dùng seed khác")


def main(argv: list[str] | None = None) -> int:
    from tools import canary_drills as cd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", action="append", choices=[s.key for s in cd.SCENARIOS])
    ap.add_argument("--seed-base", type=int, default=SEED_BASE)
    ap.add_argument("--canary-percent", type=float, default=None, help="mặc định 50 với LLM thật, 10 với mock")
    ap.add_argument("--seconds", type=float, default=None, help="giới hạn thời gian mỗi vòng (chạy thử)")
    ap.add_argument("--no-gate", action="store_true", help="bỏ phần chấm cổng phát hành")
    ap.add_argument("--resume", type=Path, default=None)
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    check_seed(args.seed_base)
    settings = get_settings()
    mode = dict(MOCK if settings.mock_llm else REAL)
    if args.canary_percent is not None:
        mode["canary_percent"] = args.canary_percent
    if args.seconds is not None:
        mode.update(aa=args.seconds, max=args.seconds)
    scenarios = [s if settings.mock_llm else replace(s, title=REAL_TITLES.get(s.key, s.title))
                 for s in cd.SCENARIOS if not args.only or s.key in args.only]
    p = plan([s.key for s in scenarios], args.rounds, mode, not args.no_gate)
    if args.plan:
        print(p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    problems = missing_inputs(settings)
    if problems:
        # kiểm tra TRƯỚC khi chạy MediaPipe, train gói yếu hay gọi LLM (models/ và data/ không commit)
        print("Thí nghiệm C chưa chạy được:\n" + "\n".join(f"  - {x}" for x in problems)
              + "\nKiểm tra toàn bộ: python -m tools.gd7_preflight --for c", file=sys.stderr)
        return 2
    stem = result_path(args.out, meta, "x").stem
    raw = args.resume or args.out / f"{stem}_raw.jsonl"
    if args.resume and ("_MOCK" in raw.name) != settings.mock_llm:
        raise SystemExit("--resume: không trộn kết quả mock với kết quả LLM thật")
    payload = run(settings, meta, scenarios, args.rounds, args.seed_base, mode, raw, args.max_calls or round(1.5 * p["calls_expected_est"]),
                  gate=not args.no_gate)
    payload["plan"] = p
    from experiments.report import markdown_c

    jp, mp = write_results(args.out, meta, {**payload, "raw": raw.name}, markdown_c(payload))
    if meta["warning"]:
        print(meta["warning"])
    print(markdown_c(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0 if payload["complete"] else 2


def stable_bundle(settings: Settings) -> Path:
    """Gói stable như máy chủ live dùng: LIVE_BUNDLE (nếu đặt), không thì gói trong releases.toml."""
    from backend.release import bundle_path, load_release_config

    return bundle_path(settings, "stable", load_release_config(settings.release_config_path).versions["stable"])


def missing_inputs(settings: Settings) -> list[str]:
    """Những gì C cần mà máy chưa có: gói nhận dạng stable và 30 video QIPEDC."""
    from backend.vocab import load_vocab
    from data_collection.download_references import DEFAULT_OUT as REF_DIR

    out = []
    bundle = stable_bundle(settings)
    if not (bundle / "bundle.json").is_file():
        out.append(f"thiếu gói nhận dạng stable {bundle} (bundle.json): chép gói vào models/recognizer/ "
                   "hoặc đặt LIVE_BUNDLE trong .env")
    entries = load_vocab().with_qipedc
    have = sum((Path(REF_DIR) / "videos" / e.qipedc.filename).is_file() for e in entries if e.qipedc is not None)
    if have < len(entries):
        out.append(f"mới có {have}/{len(entries)} video QIPEDC trong {Path(REF_DIR) / 'videos'}: "
                   "python -m data_collection.download_references")
    return out


def run(settings: Settings, meta: dict[str, Any], scenarios: list[Any], rounds: int, seed_base: int, mode: dict[str, float],
        raw: Path, max_calls: int, gate: bool) -> dict[str, Any]:
    from backend.recognition.bundle import configure_inference_threads
    from backend.release import load_release_config
    from tools import canary_drills as cd
    from tools.phoenix_local import port_open
    from tools.replay_traffic import KeypointCache, frame_config, load_clips

    configure_inference_threads()
    cd.register_drill_versions()
    cfg = frame_config(settings)
    clips = load_clips(cfg)
    cache = KeypointCache.load_or_build(clips, cfg)
    base = load_release_config(settings.release_config_path)
    weak = cd.train_weak_bundle(stable_bundle(settings))
    phoenix = port_open(6006)
    budget = None if settings.mock_llm else GuardedClient(LLMClient.from_settings(settings), max_calls, raise_on_stop=False)

    def factory(s: Settings, seed: int) -> Any:
        return cd.mock_client(s, seed) if budget is None else budget

    def stopped() -> str | None:
        return budget.stopped if budget is not None else None

    tag = raw.name.removesuffix("_raw.jsonl")
    opts = cd.DrillOptions(seed_base=seed_base, canary_percent=mode["canary_percent"], mock_llm=settings.mock_llm,
                           client_factory=factory, abort=lambda: stopped() is not None,
                           raw_dir=ROOT / "logs" / "exp_c_raw" / tag, otel_project="visign-exp-c")
    done = read_jsonl(raw) if raw.exists() else []
    have = {(d["part"], d["scenario"], d.get("round", 0)) for d in done}
    known: dict[str, Any] = {}

    def keep(part: str, row: dict[str, Any]) -> None:
        row = {"part": part, **row}
        append_jsonl(raw, row)
        done.append(row)

    for sc in scenarios if gate else []:
        if ("gate", sc.key, 0) in have or stopped():
            continue
        try:
            g = cd.run_gate_drill(sc, settings, clips, cache, weak, phoenix, opts, known=known,
                                  gate_dir=ROOT / "logs" / "exp_c_gate" / tag)
        except Exception:
            if stopped():                       # hết hạn mức giữa lúc chấm: để --resume làm lại
                break
            raise
        if not stopped():
            keep("gate", g)
            print(f"cổng {sc.key}: {'đạt' if g['passed'] else 'CHẶN'} {g['reason'] or ''}", flush=True)
    for sc in scenarios:
        timed = replace(sc, duration_s=mode["aa"] if sc.key == "aa" else mode["max"])
        for rnd in range(1, rounds + 1):
            if ("rollback", sc.key, rnd) in have or stopped():
                continue
            r = cd.run_one(timed, rnd, settings, clips, cache, weak, phoenix, opts=opts, skip_gate=True)
            if r["aborted"] or stopped():
                break
            r.update(title=sc.title, expect_rollback=sc.expect_rollback)
            keep("rollback", r)
            print(f"[{rnd}/{rounds}] {sc.key}: rollback={r['rolled_back']} sau {r['seconds_to_rollback']} s "
                  f"({', '.join(r['violated']) or '-'}), canary {r['canary_sessions_affected']}/{r['sessions_total']} phiên", flush=True)
    if stopped():
        print(f"DỪNG SỚM: {stopped()}\nChạy tiếp: thêm --resume {raw}", flush=True)
    return {"complete": stopped() is None, "stopped": stopped(), "seed_base": seed_base, "rounds": rounds, "mode": mode,
            "llm_calls": None if budget is None else budget.calls, "date": time.strftime("%Y-%m-%d"),
            "rollback_config": base.rollback.for_backend(meta["llm_backend"]).model_dump(),
            "gate_config": base.gate.model_dump(),
            "gate": [d for d in done if d["part"] == "gate"], "runs": [d for d in done if d["part"] == "rollback"]}


if __name__ == "__main__":
    raise SystemExit(main())
