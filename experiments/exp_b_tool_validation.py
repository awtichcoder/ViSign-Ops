"""Thí nghiệm B: bật/tắt XÁC THỰC ĐẦU RA CÔNG CỤ (keypoint và gloss), bơm lỗi có seed vào đầu ra công cụ.

    python -m experiments.exp_b_tool_validation --plan
    python -m experiments.exp_b_tool_validation --budget-usd 5      # cần MOCK_LLM=false. Bị dừng: chạy lại cùng lệnh để tiếp tục
    python -m experiments.exp_b_tool_validation --allow-mock        # chỉ thử pipeline (dùng seed chạy dò), kết quả đánh dấu MOCK

Hai điều kiện: thường (tỷ lệ bơm 0%) và bơm lỗi 5%, 20%. Thiết kế và chỉ số chốt trước khi chạy: docs/gd7/ke_hoach_phan_tich.md.

Phần gloss (Công cụ 2 -> GlossValidator -> ghép câu): bộ câu cố định v1, mỗi gloss bị thay bằng một đầu ra lỗi với xác suất p.
  unknown_gloss (nhãn ngoài từ điển), conf_out_of_range (độ tin cậy > 1 hoặc < 0), window_inverted (cửa sổ đảo: gloss vẫn ĐÚNG).
Phần keypoint (Công cụ 1 -> KeypointValidator -> nhận dạng -> ghép câu): luồng ký liên tục từ 30 video QIPEDC, p = tỷ lệ frame lỗi,
  lỗi theo đợt 15 frame (0,5 s).
  wrong_dim (thiếu một điểm ở tay hoặc thân), nan, out_of_frame (tay văng 1,2-3 lần bề rộng ảnh), ts_backward (mốc lùi 0,5-1,5 s).
  Gloss nhận được gom theo ranh giới câu biết trước (2-5 lượt ký một câu) rồi ghép câu như phần gloss.

Bật: đầu ra lỗi bị loại và ghi log. Tắt: đi thẳng vào bước sau. Xác thực đầu ra LLM luôn BẬT như khi chạy thật (retry 3 kèm lỗi,
format+semantic): thí nghiệm chỉ thay cổng xác thực công cụ.
Đầu vào LLM giống hệt nhau chỉ gọi LLM một lần và dùng chung kết quả, nên chênh lệch bật/tắt chỉ đến từ câu có lỗi.
Gói stable đã HỌC 30 video này: chỉ so bật với tắt, không dùng làm độ chính xác của hệ thống.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from backend.compose.cache import TranslationCache
from backend.compose.composer import SentenceComposer
from backend.config import Settings, get_settings
from backend.llm.client import LLMClient
from backend.recognition.validator import GlossValidator
from backend.schemas.gloss import GlossPrediction
from backend.validation_log import ValidationLogger
from backend.vocab import load_vocab
from experiments.common import (
    GuardedClient,
    RunFiles,
    StopExperiment,
    add_common_args,
    append_jsonl,
    guard_backend,
    guard_budget,
    mcnemar_p,
    pct,
    print_plan,
    rate,
    read_jsonl,
    rpm_of,
    write_results,
)
from experiments.gloss_sequences import items, load

NAME = "exp_b_tool_validation"
RATES = (0.0, 0.05, 0.20)
# seed đánh giá chỉ dùng với LLM thật; mock luôn dùng seed chạy dò, nên không ai thấy trước kết quả trên seed đánh giá
SEEDS = {"real": {"gloss": 7301, "keypoint": 7401}, "mock": {"gloss": 7351, "keypoint": 7451}}
MODES = {"on": True, "off": False}
GLOSS_FAULTS = ("unknown_gloss", "conf_out_of_range", "window_inverted")
UNKNOWN = ("đồ uống", "cảm ơn", "trường học")         # không có trong từ điển v4 (có test)
KP_FAULTS = ("wrong_dim", "nan", "out_of_frame", "ts_backward")
BURST = 15
REPEATS = 2                                          # số lần bơm lỗi khác nhau trên mỗi câu (phần gloss)
PASSES = 10                                          # số lượt 30 video trong luồng keypoint
SENTENCE_LENGTHS = (2, 3, 4, 5)
METRICS = ("wrong", "dirty", "compose_error", "fallback", "crash")


# ---- bơm lỗi: gloss ----------------------------------------------------------------------------------------------
def candidates(seq: list[tuple[str, float]]) -> list[dict[str, Any]]:
    """Đầu ra thô của mô hình nhận dạng cho một câu (trước cổng xác thực)."""
    return [{"gloss": g, "confidence": c, "window_start_ms": i * 3000, "window_end_ms": i * 3000 + 2667}
            for i, (g, c) in enumerate(seq)]


def corrupt(cand: dict[str, Any], fault: str, rng: random.Random) -> dict[str, Any]:
    out = dict(cand)
    if fault == "unknown_gloss":
        out["gloss"] = rng.choice(UNKNOWN)
    elif fault == "conf_out_of_range":
        out["confidence"] = round(rng.uniform(1.1, 3.0) if rng.random() < 0.5 else rng.uniform(-1.0, -0.1), 2)
    elif fault == "window_inverted":
        out["window_start_ms"], out["window_end_ms"] = cand["window_end_ms"], cand["window_start_ms"]
    else:
        raise ValueError(fault)
    return out


def inject(row: dict[str, Any], p: float, repeat: int, seed: int) -> tuple[list[dict[str, Any]], list[str]]:
    """Cùng câu + cùng lần lặp: tỷ lệ cao hơn thì CHỨA các lỗi của tỷ lệ thấp hơn (cùng số ngẫu nhiên)."""
    h = int.from_bytes(hashlib.sha256(f"{seed}/{repeat}/{row['id']}".encode()).digest()[:8], "big")
    rng = random.Random(h)
    out, faults = [], []
    for c in candidates(items(row)):
        u, fault, sub = rng.random(), rng.choice(GLOSS_FAULTS), random.Random(rng.random())
        if u < p:
            c = corrupt(c, fault, sub)
            faults.append(fault)
        out.append(c)
    return out, faults


# ---- bơm lỗi: keypoint -------------------------------------------------------------------------------------------
def corrupt_parts(parts: Any, t_ms: int, fault: str, rng: np.random.Generator) -> tuple[Any, int] | None:
    """(RawParts, mốc thời gian) của một frame -> bản lỗi. None nếu frame không có phần để làm hỏng (vd. không thấy tay)."""
    hands = {n: getattr(parts, n) for n in ("left_hand", "right_hand") if getattr(parts, n) is not None}
    if fault == "ts_backward":
        return parts, t_ms - int(rng.integers(500, 1501))
    if fault == "wrong_dim":
        target = {**hands, **({"pose": parts.pose} if parts.pose is not None else {})}
        if not target:
            return None
        name = sorted(target)[int(rng.integers(len(target)))]
        return replace(parts, **{name: target[name][:-1]}), t_ms
    if fault == "nan":
        target = hands or ({"pose": parts.pose} if parts.pose is not None else {})
        return (replace(parts, **{n: np.full_like(v, np.nan) for n, v in target.items()}), t_ms) if target else None
    if fault == "out_of_frame":
        if not hands:
            return None
        dx = float(rng.uniform(1.2, 3.0)) * (1 if rng.random() < 0.5 else -1)
        return replace(parts, **{n: v + np.array([dx, 0, 0], dtype=v.dtype) for n, v in hands.items()}), t_ms
    raise ValueError(fault)


def fault_plan(n: int, p: float, seed: int) -> dict[int, str]:
    """{chỉ số frame: loại lỗi}, theo đợt BURST frame liền, ~p số frame. Tỷ lệ cao chứa các đợt của tỷ lệ thấp."""
    rng = np.random.default_rng(seed)
    blocks = rng.permutation(n // BURST)
    kinds = rng.integers(0, len(KP_FAULTS), size=len(blocks))
    return {int(blocks[j]) * BURST + k: KP_FAULTS[kinds[j]] for j in range(round(p * n / BURST)) for k in range(BURST)}


def sentence_bounds(n_signs: int) -> list[tuple[int, int]]:
    """Chia các lượt ký liên tiếp thành câu 2, 3, 4, 5, 2, 3... gloss. Phần dư không đủ câu thì bỏ."""
    out, i, j = [], 0, 0
    while i + SENTENCE_LENGTHS[j % 4] <= n_signs:
        out.append((i, i + SENTENCE_LENGTHS[j % 4]))
        i, j = out[-1][1], j + 1
    return out


# ---- ghép câu + chấm ---------------------------------------------------------------------------------------------
def lcs(a: list[Any], b: list[Any]) -> int:
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            t[i + 1][j + 1] = t[i][j] + 1 if x == y else max(t[i][j + 1], t[i + 1][j])
    return t[-1][-1]


def outcome(truth: list[str], res: dict[str, Any] | None) -> dict[str, Any]:
    """So đầu ra cuối với chuỗi gloss ĐÚNG. res=None: không còn gloss nào để ghép (không có câu)."""
    crash = None if res is None else res["crash"]
    got = [] if res is None else res["glosses"]
    conf = None if res is None else res["confidence"]
    matched = lcs(truth, got)
    bad_conf = conf is not None and not 0 <= conf <= 1
    dirty = crash is not None or matched < len(got) or bad_conf
    return {"crash": crash is not None, "crash_type": crash, "no_sentence": res is None,
            "dirty": dirty,                                             # lỗi công cụ lọt tới người dùng
            "wrong": dirty or got != truth,                             # câu sai: khác chuỗi ký ở bất kỳ điểm nào (kể cả thiếu gloss)
            "compose_error": crash is not None or bool(res and res["errors"]),      # lỗi ở bước ghép câu: lần thử bị loại hoặc ném lỗi
            "fallback": bool(res and res["source"] == "fallback"), "matched": matched, "truth": len(truth)}


class MemoComposer:
    """Ghép câu, mỗi đầu vào khác nhau chỉ gọi LLM một lần; kết quả ghi ngay ra file nên bị dừng thì chạy tiếp không gọi lại."""

    def __init__(self, client: GuardedClient, settings: Settings, files: RunFiles) -> None:
        self.client, self.path = client, files.raw
        self.memo = {r["key"]: r for r in read_jsonl(files.raw)} if files.raw.exists() else {}
        self.comp = SentenceComposer(client, settings, cache=TranslationCache(0), max_retries=3, retry_with_error=True,   # type: ignore[arg-type]
                                     validation_level="format+semantic",
                                     logger=ValidationLogger(files.errors, stage=f"{NAME}/compose"))

    def __call__(self, glosses: list[GlossPrediction]) -> dict[str, Any] | None:
        if not glosses:
            return None
        key = repr([(g.gloss, g.confidence) for g in glosses])
        if key not in self.memo:
            waited, res, crash = self.client.waited_s, None, None
            try:
                res = self.comp.compose(glosses)
            except StopExperiment:
                raise
            except Exception as e:  # noqa: BLE001  (máy chủ live cũng bắt mọi lỗi ở đây và mất câu)
                crash = type(e).__name__
            self.memo[key] = {
                "key": key, "crash": crash, "glosses": [] if res is None else list(res.translation.glosses),
                "confidence": None if res is None else res.translation.confidence, "source": None if res is None else res.source,
                "errors": [] if res is None else [t for _, t, _, _ in res.errors], "attempts": 0 if res is None else res.attempts,
                "tokens": 0 if res is None else res.input_tokens + res.output_tokens,
                "latency_ms": None if res is None else round(res.latency_ms - 1000 * (self.client.waited_s - waited), 1)}
            append_jsonl(self.path, self.memo[key])
        return self.memo[key]


def record(part: str, unit: str, p: float, mode: str, faults: list[str], truth: list[str], res: dict[str, Any] | None,
           rejected: int) -> dict[str, Any]:
    return {"part": part, "unit": unit, "rate": p, "mode": mode, "faults": faults, "rejected": rejected, **outcome(truth, res),
            "attempts": 0 if res is None else res["attempts"], "tokens": 0 if res is None else res["tokens"],
            "latency_ms": None if res is None else res["latency_ms"]}


# ---- hai phần ----------------------------------------------------------------------------------------------------
def run_gloss(compose: MemoComposer, rows: list[dict[str, Any]], repeats: int, seed: int, files: RunFiles) -> list[dict[str, Any]]:
    out = []
    for rep in range(repeats):
        for row in rows:
            truth = [g for g, _ in items(row)]
            for p in RATES:
                cands, faults = inject(row, p, rep, seed)
                for mode, enabled in MODES.items():
                    v = GlossValidator(ValidationLogger(files.errors, stage=f"{NAME}/gloss") if enabled else None, enabled)
                    kept = [g for g in (v.check(dict(c)) for c in cands) if g is not None]
                    out.append(record("gloss", f"{row['id']}/{rep}", p, mode, faults, truth, compose(kept), sum(v.rejected.values())))
    return out


def recognize(predictor: Any, raw: np.ndarray, ts: np.ndarray, aspect: float, faulty: dict[int, tuple[Any, int]], enabled: bool
              ) -> tuple[list[GlossPrediction], list[int], dict[str, Any]]:
    """Cho cả luồng đi đúng đường của LiveSession._on_frame. -> (gloss, mốc phát, thống kê frame)."""
    from backend.keypoints.normalize import split_raw
    from backend.keypoints.validator import KeypointValidator
    from backend.recognition.online import OnlineRecognizer

    v, rec = KeypointValidator(enabled=enabled, check_order=True), OnlineRecognizer(predictor, aspect=aspect)
    glosses, times, crashes, caught = [], [], Counter(), Counter()
    for i, t in enumerate(ts):
        parts, t_ms = faulty.get(i, (None, 0))
        if parts is None:
            parts, t_ms = split_raw(raw[i]), int(round(t))
        try:
            x = v.model_input(v.check(parts, t_ms, aspect), parts)
            caught[v.last_error] += i in faulty and v.last_error is not None
            pred = rec.push(x, t_ms) if x is not None else None
        except Exception as e:  # noqa: BLE001  (KeypointPipeline bắt lỗi, báo cảnh báo và bỏ frame)
            crashes[type(e).__name__] += 1
            continue
        if pred is not None:
            glosses.append(pred)
            times.append(int(round(t)))
    return glosses, times, {"faulty_frames": len(faulty), "caught_frames": sum(caught.values()), "frame_crashes": sum(crashes.values()),
                            "crash_types": dict(crashes)}


def run_keypoint(compose: MemoComposer, passes: int, seed: int, predictor: Any, clips: list[Any] | None = None
                 ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from backend.keypoints.normalize import split_raw
    from training.data import load_clips
    from training.latency import build_stream, score

    vocab = load_vocab().labels
    index = {g: i for i, g in enumerate(vocab)}
    clips = clips or [c for c in load_clips(sources=("qipedc",)) if c.gloss in set(predictor.labels)]
    raw, ts, signs, aspect = build_stream(clips, passes, np.random.default_rng(seed), augment=True)
    bounds = sentence_bounds(len(signs))
    starts = np.array([signs[a][1] for a, _ in bounds] + [signs[bounds[-1][1]][1] if bounds[-1][1] < len(signs) else np.inf])
    out, cells = [], []
    for p in RATES:
        faulty: dict[int, tuple[Any, int]] = {}
        kinds: dict[int, str] = {}
        for i, f in fault_plan(len(raw), p, seed + 1).items():
            bad = corrupt_parts(split_raw(raw[i]), int(round(ts[i])), f, np.random.default_rng([seed + 2, i]))
            if bad is not None:
                faulty[i], kinds[i] = bad, f
        by_sentence: dict[int, list[str]] = {}
        for i, f in kinds.items():
            s = int(np.searchsorted(starts, ts[i], side="right")) - 1
            by_sentence.setdefault(max(s, 0), []).append(f)
        for mode, enabled in MODES.items():
            glosses, times, st = recognize(predictor, raw, ts, aspect, faulty, enabled)
            sc = score(signs, [(t, index[g.gloss]) for t, g in zip(times, glosses)], 0.0)
            tp = round(sc["recall"] * len(signs))
            cells.append({"rate": p, "mode": mode, "frames": len(ts), **st, "recall": rate(tp, len(signs)),
                          "false_per_100": 100 * (sc["emissions"] - tp) / len(signs), "f1": sc["f1"]})
            groups: list[list[GlossPrediction]] = [[] for _ in bounds]
            for t, g in zip(times, glosses):
                s = max(int(np.searchsorted(starts, t, side="right")) - 1, 0)
                if s < len(bounds):
                    groups[s].append(g)
            for s, (a, b) in enumerate(bounds):
                out.append(record("keypoint", f"c{s:03d}", p, mode, sorted(set(by_sentence.get(s, []))),
                                  [vocab[signs[k][0]] for k in range(a, b)], compose(groups[s]), 0))
            print(f"  keypoint {p:.0%} {mode}: nhận đúng {sc['recall']:.1%}, frame ném lỗi {st['frame_crashes']}", flush=True)
    return out, {"bundle": predictor.config.version, "clips": len(clips), "signs": len(signs), "sentences": len(bounds),
                 "burst_frames": BURST, "cells": cells}


# ---- tổng hợp ----------------------------------------------------------------------------------------------------
def aggregate(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in RATES:
        for mode in MODES:
            rs = [d for d in done if d["rate"] == p and d["mode"] == mode]
            if not rs:
                continue
            lat = [d["latency_ms"] for d in rs if d["latency_ms"] is not None and d["attempts"]]
            out.append({"rate": p, "mode": mode, "n": len(rs), "with_fault": sum(bool(d["faults"]) for d in rs),
                        **{m: rate(sum(d[m] for d in rs), len(rs)) for m in (*METRICS, "no_sentence")},
                        "gloss_kept": rate(sum(d["matched"] for d in rs), sum(d["truth"] for d in rs)),
                        "mean_attempts": sum(d["attempts"] for d in rs) / len(rs), "tokens": sum(d["tokens"] for d in rs),
                        "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95)})
    return out


def paired(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Bật so với tắt trên cùng câu, cùng lỗi bơm (McNemar chính xác)."""
    out = []
    for p in RATES:
        val = {(d["unit"], d["mode"]): d for d in done if d["rate"] == p}
        units = {u for u, m in val if m == "on" and (u, "off") in val}
        for m in METRICS:
            a = sum(val[(u, "on")][m] and not val[(u, "off")][m] for u in units)
            b = sum(val[(u, "off")][m] and not val[(u, "on")][m] for u in units)
            out.append({"rate": p, "metric": m, "n": len(units), "only_on": a, "only_off": b, "p_mcnemar": mcnemar_p(a, b)})
    return out


def by_fault(done: list[dict[str, Any]], faults: tuple[str, ...]) -> list[dict[str, Any]]:
    """Câu có ĐÚNG một loại lỗi, ở tỷ lệ bơm cao nhất: loại lỗi nào gây hậu quả gì."""
    out = []
    for f in faults:
        for mode in MODES:
            rs = [d for d in done if d["rate"] == max(RATES) and d["mode"] == mode and set(d["faults"]) == {f}]
            if rs:
                out.append({"fault": f, "mode": mode, "n": len(rs), **{m: sum(d[m] for d in rs) for m in METRICS},
                            "crash_types": dict(Counter(d["crash_type"] for d in rs if d["crash"]))})
    return out


def summary(done: list[dict[str, Any]], faults: tuple[str, ...]) -> dict[str, Any]:
    return {"cells": aggregate(done), "pairs": paired(done), "by_fault": by_fault(done, faults)}


# ---- chạy --------------------------------------------------------------------------------------------------------
def plan(rows: list[dict[str, Any]], repeats: int, passes: int = PASSES, part: str = "all") -> dict[str, Any]:
    """Phần gloss: đếm đúng số đầu vào LLM khác nhau. Phần keypoint: chỉ ước lượng (phụ thuộc kết quả nhận dạng)."""
    from experiments.estimate import retry_calls

    clean: set[str] = set()
    unknown: set[str] = set()
    for rep in range(repeats) if part != "keypoint" else ():
        for row in rows:
            for p in RATES:
                cands, _ = inject(row, p, rep, SEEDS["real"]["gloss"])
                for enabled in MODES.values():
                    v = GlossValidator(enabled=enabled)
                    kept = [g for g in (v.check(dict(c)) for c in cands) if g is not None]
                    if len(kept) >= 2:
                        bad = any(g.gloss in UNKNOWN for g in kept)         # gloss ngoài từ điển: không lần thử nào đạt schema
                        (unknown if bad else clean).add(repr([(g.gloss, g.confidence) for g in kept]))
    kp = 0 if part == "gloss" else len(sentence_bounds(30 * passes))
    return {"sentences": len(rows), "repeats": repeats, "clean_inputs": len(clean), "faulty_inputs": len(unknown),
            "keypoint_sentences": kp, "calls_min": len(clean) + 4 * len(unknown) + kp,
            "calls_expected": round((len(clean) + 3 * kp) * retry_calls()) + 4 * len(unknown),      # GIẢ ĐỊNH 3 đầu vào khác nhau mỗi câu
            "calls_max": 4 * (len(clean) + len(unknown) + 5 * kp)}


def run(settings: Settings, rows: list[dict[str, Any]], repeats: int, passes: int, part: str, seeds: dict[str, int], files: RunFiles,
        client: GuardedClient, predictor: Any = None, clips: list[Any] | None = None) -> dict[str, Any]:
    compose = MemoComposer(client, settings, files)
    payload: dict[str, Any] = {"gloss": None, "keypoint": None}
    stopped = None
    try:
        if part in ("all", "gloss"):
            payload["gloss"] = {"sentences": len(rows), "repeats": repeats, "seed": seeds["gloss"],
                                **summary(run_gloss(compose, rows, repeats, seeds["gloss"], files), GLOSS_FAULTS)}
        if part in ("all", "keypoint"):
            done, info = run_keypoint(compose, passes, seeds["keypoint"], predictor, clips)
            payload["keypoint"] = {**info, "recognition": info["cells"], "seed": seeds["keypoint"], **summary(done, KP_FAULTS)}
    except StopExperiment as e:                 # phần chưa xong để trống; lần chạy tiếp dùng lại mọi câu đã ghép
        stopped = str(e)
        print(f"DỪNG SỚM: {stopped}\nChạy lại cùng lệnh để tiếp tục.", flush=True)
    files.finish(stopped is None, stopped, client)
    return {"complete": stopped is None, "stopped": stopped, "spending": files.spending(), **payload}


def main(argv: list[str] | None = None) -> int:
    from experiments.report import markdown_b

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--part", choices=("all", "gloss", "keypoint"), default="all")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N câu đầu (chạy thử)")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="số lần bơm lỗi khác nhau trên mỗi câu")
    ap.add_argument("--passes", type=int, default=PASSES, help="số lần lặp 30 video trong luồng keypoint")
    ap.add_argument("--bundle", type=Path, default=None, help="gói nhận dạng cho phần keypoint (mặc định: gói stable)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    data = load()
    rows = data["sequences"][: args.limit]                  # gồm cả câu 1 gloss: gloss lỗi vẫn tới người dùng
    p = plan(rows, args.repeats, args.passes, args.part)
    if args.plan:
        print_plan(settings, p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    guard_budget(settings, args.budget_usd, NAME)
    seeds = SEEDS[meta["llm_backend"]]
    meta.update(sequences=f"v{data['version']} seed {data['seed']}", fault_seeds=seeds)
    predictor = None
    if args.part != "gloss":
        # Kiểm tra và nạp gói nhận dạng TRƯỚC khi gọi LLM: thiếu gói mà để phần gloss chạy xong mới báo lỗi thì các lần gọi
        # LLM đã tốn sẽ không có file kết quả (models/ không commit, máy mới clone sẽ không có gói).
        from backend.recognition.bundle import configure_inference_threads, load_bundle
        from backend.release import bundle_path, load_release_config

        spec = load_release_config(settings.release_config_path).versions["stable"]
        bundle = args.bundle or bundle_path(settings, "stable", spec)
        if not (bundle / "bundle.json").is_file():
            print(f"Không thấy gói nhận dạng {bundle} (thiếu bundle.json). Thư mục models/ không commit: chép gói vào, "
                  f"chỉ định bằng --bundle, hoặc chỉ chạy phần LLM với --part gloss.", file=sys.stderr)
            return 2
        configure_inference_threads()
        predictor = load_bundle(bundle)
    files = RunFiles(args.out, meta, {"model": meta["model"], "prompt": meta["prompt_version"], "sequences": meta["sequences"],
                                      "part": args.part, "limit": args.limit, "repeats": args.repeats, "passes": args.passes,
                                      "seeds": seeds, "bundle": None if predictor is None else predictor.config.version,
                                      "temperature": meta["temperature"], "reasoning_effort": meta["reasoning_effort"],
                                      "max_tokens": meta["max_tokens"]}, args.fresh)
    client = GuardedClient(LLMClient.from_settings(settings), args.max_calls or p["calls_max"], budget_usd=args.budget_usd,
                           ledger=files.ledger, rpm=rpm_of(settings, args))
    payload = {"plan": p, **run(settings, rows, args.repeats, args.passes, args.part, seeds, files, client, predictor)}
    jp, mp = write_results(args.out, meta, payload, markdown_b(payload), files.stem)
    if meta["warning"]:
        print(meta["warning"])
    print(markdown_b(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0 if payload["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
