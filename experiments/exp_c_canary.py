"""Thí nghiệm C: cổng phát hành + canary và rollback (A/A + 4 kịch bản), chạy lại bằng SEED MỚI.

    python -m experiments.exp_c_canary --plan
    python -m experiments.exp_c_canary --budget-usd 40       # cần MOCK_LLM=false. Bị dừng: chạy lại cùng lệnh để tiếp tục
    python -m experiments.exp_c_canary --allow-mock --only aa --rounds 1 --seconds 60      # chỉ thử pipeline

Vì sao seed mới: các điều kiện thêm của quy tắc rollback (sai số đo theo phiên, chênh >= 20 ms, sàn lỗi 2%, ngưỡng số
gloss mỗi frame) đã được HIỆU CHỈNH trên các vòng chạy của GĐ6. Báo cáo chỉ dùng số của script này. Seed của GĐ6 nằm trong
0-999, nên --seed-base dưới 1000 bị từ chối.

Hai phần:
1. cổng phát hành: mỗi canary được chấm offline, rồi dựng máy chủ có cổng, router 100% (tools.canary_drills.run_gate_drill);
2. rollback: BỎ cổng, cho canary lỗi vào thật để đo có rollback không, sau bao lâu, bao nhiêu phiên bị ảnh hưởng.

Với LLM thật:
- kịch bản (b) dùng LLM thật với prompt bỏ ví dụ, nên đo luôn tỷ lệ sai thật (GĐ6 giả định 40%);
- mỗi bên cần 100 câu mới xét ngưỡng theo câu, nên canary chạy 50% (10% cần khoảng 5 lần thời gian ở (b), (c)). Chỉ số chính là số
  câu và thời gian tới khi phát hiện. Số phiên bị ảnh hưởng ở 10% chỉ là số QUY ĐỔI (`at_percent`), không phải số đo;
- hết ngân sách hoặc hạn mức thì dừng, vòng đang dở bị bỏ, chạy lại cùng lệnh thì làm tiếp các vòng còn thiếu;
- mock luôn dùng seed chạy dò (7500+vòng), không đụng tới seed đánh giá (7000+vòng).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ROOT, Settings, get_settings
from backend.llm.client import LLMClient
from experiments.common import (
    GuardedClient,
    RunFiles,
    add_common_args,
    append_jsonl,
    guard_backend,
    guard_budget,
    print_plan,
    read_jsonl,
    rpm_of,
    write_results,
)

NAME = "exp_c_canary"
SEED_BASE = 7000
PILOT_SEED_BASE = 7500
REAL_TITLES = {"prompt_noex": "(b) prompt bỏ ví dụ"}        # LLM thật: không còn giả định 40% của mock
CALIBRATION_SEEDS = range(1000)                  # mọi vòng của GĐ6 nằm trong khoảng này
REAL = {"canary_percent": 50.0, "aa": 900.0, "max": 1200.0}
MOCK = {"canary_percent": 10.0, "aa": 360.0, "max": 480.0}
MIN_SENTENCES = {"mock": 20, "real": 100}     # min_sentences_* trong releases.toml
SENTENCES_PER_S = 0.7           # câu gọi LLM mỗi giây của 8 phiên song song (đo ở GĐ6: 0,6-0,7)
MIN_SESSIONS_S = 110.0          # (a), (d) không chờ đủ câu: chỉ chờ đủ phiên và frame


def plan(keys: list[str], rounds: int, mode: dict[str, float], gate: bool, first_pass_n: int = 300) -> dict[str, Any]:
    """Ước lượng thô từ tải đo ở GĐ6. Cận trên: mọi kịch bản chạy hết giờ (không rollback sớm). (c): mỗi câu canary
    tốn 4 lần gọi. Dự kiến: (b), (c) rollback khi bên ít câu hơn đủ 100 câu; (a), (d) khi đủ phiên và frame."""
    share = mode["canary_percent"] / 100
    to_100 = min(100 / (SENTENCES_PER_S * max(0.01, min(share, 1 - share))), mode["max"])
    total = {"max": [0.0, 0.0], "expected": [0.0, 0.0]}
    for k in keys:
        per = 1 + (3 * share if k == "schema_broken" else share if k == "prompt_noex" else 0)
        full = mode["aa"] if k == "aa" else mode["max"]
        early = full if k == "aa" else min(full, 20 + (to_100 if k in ("prompt_noex", "schema_broken") else MIN_SESSIONS_S))
        for name, dur in (("max", full), ("expected", early)):
            total[name][0] += rounds * dur * SENTENCES_PER_S * per
            total[name][1] += rounds * dur
    # cổng: mỗi canary đổi prompt/schema gọi 2 x first_pass_n; mỗi canary dựng máy chủ 25 s (~25 lần gọi)
    text = sum(k in ("prompt_noex", "schema_broken") for k in keys)
    calls, secs = (2 * first_pass_n * text + 25 * len(keys), 60 * len(keys) + 2 * first_pass_n * text * 3 / 8) if gate else (0, 0)
    return {"scenarios": keys, "rounds": rounds, "canary_percent": mode["canary_percent"], "gate_calls": calls,
            "calls_min": round(total["expected"][0] * 0.8 + calls),
            **{f"calls_{n}": round(c + calls) for n, (c, _) in total.items()},
            "minutes_expected_est": round((total["expected"][1] + secs) / 60), "minutes_upper_est": round((total["max"][1] + secs) / 60)}


def at_percent(row: dict[str, Any], percent: float = 10.0, min_sessions: int = 3, reps: int = 2000, seed: int = 0
               ) -> dict[str, float] | None:
    """ƯỚC TÍNH (không đo) số phiên canary bị ảnh hưởng và thời gian nếu canary nhận `percent`% thay vì % đã chạy.

    Mô phỏng: các phiên nối nhau trên `parallel` luồng, mỗi phiên vào canary với xác suất `percent`%, câu (hoặc frame) đến đều với tốc
    độ đã đo ở vòng này. Phát hiện khi phía canary có cùng lượng bằng chứng như vòng đã chạy và đủ `min_sessions` phiên.
    - Ngưỡng theo câu: bằng chứng là số câu gọi LLM. Nếu ở vòng đã chạy chính stable mới là bên đủ mẫu sau cùng, số câu canary bị thừa
      ra, nên chỉ tính mức tối thiểu của quy tắc; ở 10% stable luôn đủ trước.
    - Ngưỡng khác: bằng chứng là số frame.
    Phải mô phỏng chứ không chia tỷ lệ: vòng nào tình cờ có nhiều phiên canary thì phát hiện sớm hơn. -> trung vị và khoảng 5-95%."""
    if not row["rolled_back"]:
        return None
    m, secs, k = row["metrics_at_rollback"], row["seconds_to_rollback"], row["parallel"]
    if set(row["violated"]) & {"first_pass", "error_rate", "latency_sentence_p95"}:
        c, s = (row["sentences_seen"][x]["llm"] for x in ("canary", "stable"))
        least = MIN_SENTENCES["mock" if row["llm_backend"] == "mock" else "real"]
        need = min(c, least) if s <= 1.15 * least else c
    else:
        c, s = (m[x]["frames"] for x in ("canary", "stable"))
        need = c
    need_s = need / ((c + s) / secs / k)                                    # giây hoạt động của phiên canary
    length = secs * k / max(1.0, m["canary"]["sessions"] + m["stable"]["sessions"] - k / 2)
    q = percent / 100
    rng = np.random.default_rng(seed)
    n = int(np.ceil(max(need_s / length, min_sessions) / (q * k) * 6)) + 5    # số phiên mỗi luồng, dư để luôn phát hiện được
    when, hit = [], []
    for _ in range(reps):
        dur = length * rng.uniform(0.7, 1.3, (k, n))
        start = np.cumsum(dur, axis=1) - dur
        mine = rng.random((k, n)) < q
        a, d = start[mine], dur[mine]
        if len(a) < min_sessions or d.sum() < need_s:
            continue
        grid = np.unique(np.concatenate([a, a + d]))                        # lượng bằng chứng tuyến tính giữa hai mốc
        got = np.clip(grid[:, None] - a, 0, d).sum(axis=1)
        at = max(float(np.interp(need_s, got, grid)), float(np.sort(a)[min_sessions - 1]))
        when.append(at)
        hit.append(int((a <= at).sum()))
    (s5, s50, s95), (t5, t50, t95) = np.percentile(hit, [5, 50, 95]), np.percentile(when, [5, 50, 95])
    return {"sessions": round(float(s50)), "sessions_lo": round(float(s5)), "sessions_hi": round(float(s95)),
            "seconds": round(float(t50)), "seconds_lo": round(float(t5)), "seconds_hi": round(float(t95))}


def check_seed(seed_base: int) -> None:
    if seed_base in CALIBRATION_SEEDS:
        raise SystemExit(f"--seed-base {seed_base}: seed 0-999 đã dùng để hiệu chỉnh ở GĐ6, số liệu đánh giá phải dùng seed khác")


def main(argv: list[str] | None = None) -> int:
    from tools import canary_drills as cd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap, rpm=240)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", action="append", choices=[s.key for s in cd.SCENARIOS])
    ap.add_argument("--seed-base", type=int, default=None, help=f"mặc định {SEED_BASE} với LLM thật, {PILOT_SEED_BASE} với mock")
    ap.add_argument("--canary-percent", type=float, default=None, help="mặc định 50 với LLM thật, 10 với mock")
    ap.add_argument("--seconds", type=float, default=None, help="giới hạn thời gian mỗi vòng (chạy thử)")
    ap.add_argument("--no-gate", action="store_true", help="bỏ phần chấm cổng phát hành")
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    settings = get_settings()
    if args.seed_base is None:
        args.seed_base = PILOT_SEED_BASE if settings.mock_llm else SEED_BASE
    check_seed(args.seed_base)
    mode = dict(MOCK if settings.mock_llm else REAL)
    if args.canary_percent is not None:
        mode["canary_percent"] = args.canary_percent
    if args.seconds is not None:
        mode.update(aa=args.seconds, max=args.seconds)
    scenarios = [s if settings.mock_llm else replace(s, title=REAL_TITLES.get(s.key, s.title))
                 for s in cd.SCENARIOS if not args.only or s.key in args.only]
    from backend.release import load_release_config

    rel = load_release_config(settings.release_config_path)
    p = plan([s.key for s in scenarios], args.rounds, mode, not args.no_gate, rel.gate.first_pass_n)
    if args.plan:
        print_plan(settings, p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    problems = missing_inputs(settings)
    if problems:
        # kiểm tra TRƯỚC khi chạy MediaPipe, train gói yếu hay gọi LLM (models/ và data/ không commit)
        print("Thí nghiệm C chưa chạy được:\n" + "\n".join(f"  - {x}" for x in problems)
              + "\nKiểm tra toàn bộ: python -m tools.gd7_preflight --for c", file=sys.stderr)
        return 2
    guard_budget(settings, args.budget_usd, NAME)
    files = RunFiles(args.out, meta, {"model": meta["model"], "seed_base": args.seed_base, "rounds": args.rounds, "mode": mode,
                                      "scenarios": [s.key for s in scenarios], "gate": not args.no_gate,
                                      "release": rel.model_dump(by_alias=True), "temperature": meta["temperature"],
                                      "reasoning_effort": meta["reasoning_effort"], "max_tokens": meta["max_tokens"]}, args.fresh)
    budget = None if settings.mock_llm else GuardedClient(
        LLMClient.from_settings(settings), args.max_calls or p["calls_max"], raise_on_stop=False, budget_usd=args.budget_usd,
        ledger=files.ledger, rpm=rpm_of(settings, args))
    payload = run(settings, meta, scenarios, args.rounds, args.seed_base, mode, files, budget, gate=not args.no_gate)
    payload["plan"] = p
    from experiments.report import markdown_c

    jp, mp = write_results(args.out, meta, {**payload, "raw": files.raw.name}, markdown_c(payload), files.stem)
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
        files: RunFiles, budget: GuardedClient | None, gate: bool) -> dict[str, Any]:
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
    raw, tag = files.raw, files.stem

    def factory(s: Settings, seed: int) -> Any:
        return cd.mock_client(s, seed) if budget is None else budget

    def stopped() -> str | None:
        return budget.stopped if budget is not None else None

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
        if budget is not None:                  # chấm cổng: lỗi mạng thì chờ rồi gọi lại, không tính cho phiên bản
            budget.wait_and_retry = True
        try:
            g = cd.run_gate_drill(sc, settings, clips, cache, weak, phoenix, opts, known=known,
                                  gate_dir=ROOT / "logs" / "exp_c_gate" / tag)
        except Exception:
            if stopped():                       # hết ngân sách giữa lúc chấm: lần chạy tiếp sẽ chấm lại
                break
            raise
        finally:
            if budget is not None:
                budget.wait_and_retry = False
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
            r["at_10_percent_est"] = at_percent(r)
            keep("rollback", r)
            print(f"[{rnd}/{rounds}] {sc.key}: rollback={r['rolled_back']} sau {r['seconds_to_rollback']} s "
                  f"({', '.join(r['violated']) or '-'}), câu gọi LLM {r['sentences_seen']}, canary "
                  f"{r['canary_sessions_affected']}/{r['sessions_total']} phiên", flush=True)
    if stopped():
        print(f"DỪNG SỚM: {stopped()}\nChạy lại cùng lệnh để tiếp tục.", flush=True)
    files.finish(stopped() is None, stopped(), budget)
    return {"complete": stopped() is None, "stopped": stopped(), "seed_base": seed_base, "rounds": rounds, "mode": mode,
            "spending": None if budget is None else {**files.spending(), "waited_s": round(budget.waited_s, 1)}, "date": time.strftime("%Y-%m-%d"),
            "rollback_config": base.rollback.for_backend(meta["llm_backend"]).model_dump(),
            "gate_config": base.gate.model_dump(),
            "gate": [d for d in done if d["part"] == "gate"], "runs": [d for d in done if d["part"] == "rollback"]}


if __name__ == "__main__":
    raise SystemExit(main())
