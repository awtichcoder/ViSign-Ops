"""Thí nghiệm B: bật/tắt XÁC THỰC ĐẦU RA CÔNG CỤ (keypoint và gloss), bơm lỗi có seed vào đầu ra công cụ.

    python -m experiments.exp_b_tool_validation --plan
    python -m experiments.exp_b_tool_validation                     # cả hai phần, cần MOCK_LLM=false
    python -m experiments.exp_b_tool_validation --part keypoint     # phần keypoint (không gọi LLM)
    python -m experiments.exp_b_tool_validation --allow-mock        # chỉ thử pipeline, kết quả đánh dấu MOCK

Phần 1, gloss (Công cụ 2 -> GlossValidator -> ghép câu): bộ câu cố định, mỗi gloss bị thay bằng một đầu ra lỗi với xác
suất 0/5/10/20%. Bật: gloss lỗi bị bỏ và ghi log. Tắt: gloss lỗi đi thẳng vào bước ghép câu. Xác thực đầu ra LLM luôn
BẬT như khi chạy thật (retry 3 kèm lỗi, format+semantic): thí nghiệm chỉ thay cổng xác thực công cụ.
  Loại lỗi: unknown_gloss (từ ngoài từ điển, như gói mô hình cũ), nan_conf, conf_over_1, none_gloss, và
  window_order (cửa sổ thời gian ngược: gloss vẫn ĐÚNG). Với window_order, bật xác thực làm MẤT một gloss đúng: đây là
  cái giá của xác thực, được tính công bằng vào kết quả.
  Đầu vào LLM giống hệt nhau (câu không trúng lỗi, hoặc hai cách cho cùng chuỗi) chỉ gọi LLM một lần và dùng chung kết
  quả, nên chênh lệch bật/tắt chỉ đến từ câu có lỗi.

Phần 2, keypoint (Công cụ 1 -> KeypointValidator -> nhận dạng), không có LLM: luồng ký liên tục dựng từ 30 video QIPEDC,
mỗi đợt lỗi kéo dài 15 frame (0,5 s), 0/10/30/50% số frame. Đo gloss nhận đúng và gloss phát nhầm. (Chạy dò trước với đợt 5
frame và tối đa 20%: bật hay tắt đều nhận đúng 100%, không phân biệt được, nên tăng mức lỗi. Seed đánh giá khác seed chạy dò.)
  Loại lỗi: nan_hand, far_hand, pose_collapse, no_pose, và shifted_hand (tay lệch nhưng còn trong giới hạn: cổng
  KHÔNG thể phát hiện, để thấy giới hạn của xác thực).
  Tắt = bỏ KeypointValidator. Bước chuẩn hóa của mô hình vẫn tự điền 0 cho frame NaN/vượt giới hạn như khi chạy thật.
  Gói stable đã HỌC 30 video này: chỉ dùng để so bật với tắt, không dùng làm độ chính xác của hệ thống.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import sys
from collections import Counter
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
    StopExperiment,
    add_common_args,
    append_jsonl,
    guard_backend,
    mcnemar_p,
    pct,
    rate,
    result_path,
    write_results,
)
from experiments.gloss_sequences import items, load

NAME = "exp_b_tool_validation"
RATES = (0.0, 0.05, 0.10, 0.20)
FAULT_SEED = 7101
MODES = {"on": True, "off": False}
GLOSS_FAULTS = ("unknown_gloss", "nan_conf", "conf_over_1", "none_gloss", "window_order")
UNKNOWN = ("đồ uống", "cảm ơn", "trường học")         # không có trong từ điển v4 (có test)
KP_FAULTS = ("nan_hand", "far_hand", "pose_collapse", "no_pose", "shifted_hand")
BURST = 15
KP_RATES = (0.0, 0.10, 0.30, 0.50)
KP_SEED = 7201                                       # 7101/7102 đã dùng khi chạy dò


# ---- phần 1: gloss ----------------------------------------------------------------------------------------------
def candidates(seq: list[tuple[str, float]]) -> list[dict[str, Any]]:
    """Đầu ra thô của mô hình nhận dạng cho một câu (trước cổng xác thực)."""
    return [{"gloss": g, "confidence": c, "window_start_ms": i * 3000, "window_end_ms": i * 3000 + 2667}
            for i, (g, c) in enumerate(seq)]


def corrupt(cand: dict[str, Any], fault: str, rng: random.Random) -> dict[str, Any]:
    out = dict(cand)
    if fault == "unknown_gloss":
        out["gloss"] = rng.choice(UNKNOWN)
    elif fault == "nan_conf":
        out["confidence"] = math.nan
    elif fault == "conf_over_1":
        out["confidence"] = round(rng.uniform(1.1, 3.0), 2)
    elif fault == "none_gloss":
        out["gloss"] = None
    elif fault == "window_order":
        out["window_start_ms"], out["window_end_ms"] = cand["window_end_ms"], cand["window_start_ms"]
    else:
        raise ValueError(fault)
    return out


def inject(row: dict[str, Any], p: float, repeat: int, seed: int = FAULT_SEED) -> tuple[list[dict[str, Any]], list[str]]:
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


def lcs(a: list[Any], b: list[Any]) -> int:
    t = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            t[i + 1][j + 1] = t[i][j] + 1 if x == y else max(t[i][j + 1], t[i + 1][j])
    return t[-1][-1]


def outcome(truth: list[str], res: Any | None, crashed: str | None) -> dict[str, Any]:
    """So đầu ra cuối với chuỗi gloss ĐÚNG (trước khi bơm lỗi)."""
    got = list(res.translation.glosses) if res is not None else []
    conf = res.translation.confidence if res is not None else None
    matched = lcs(truth, got)
    bad_conf = conf is not None and not (isinstance(conf, (int, float)) and 0 <= conf <= 1)     # NaN cũng rơi vào đây
    return {"crash": crashed, "no_sentence": res is None and crashed is None,
            "alien": matched < len(got), "bad_confidence": bad_conf,
            "dirty": crashed is not None or matched < len(got) or bad_conf,     # lỗi công cụ lọt tới người dùng
            "exact": got == truth and not bad_conf and crashed is None, "matched": matched, "truth": len(truth)}


def run_gloss(settings: Settings, rows: list[dict[str, Any]], repeats: int, raw_path: Path, max_calls: int,
              client: Any = None) -> dict[str, Any]:
    guarded = GuardedClient(client or LLMClient.from_settings(settings), max_calls)
    errors = raw_path.with_name(raw_path.name.replace("_raw.jsonl", "_errors.jsonl"))
    comp = SentenceComposer(guarded, settings, cache=TranslationCache(0), max_retries=3, retry_with_error=True,   # type: ignore[arg-type]
                            validation_level="format+semantic", logger=ValidationLogger(errors, stage=f"{NAME}/compose"))
    memo: dict[str, tuple[Any, str | None]] = {}
    done: list[dict[str, Any]] = []
    stopped = None

    def compose(glosses: list[GlossPrediction]) -> tuple[Any, str | None, bool]:
        key = repr([(g.gloss, g.confidence) for g in glosses])
        if key in memo:
            return *memo[key], True
        try:
            memo[key] = comp.compose(glosses), None
        except StopExperiment:
            raise
        except Exception as e:  # noqa: BLE001  (máy chủ live cũng bắt mọi lỗi ở đây và mất câu)
            memo[key] = None, type(e).__name__
        return *memo[key], False

    try:
        for rep in range(repeats):
            for row in rows:
                truth = [g for g, _ in items(row)]
                for p in RATES:
                    cands, faults = inject(row, p, rep)
                    for mode, enabled in MODES.items():
                        v = GlossValidator(ValidationLogger(errors, stage=f"{NAME}/gloss") if enabled else None, enabled)
                        kept = [g for g in (v.check(dict(c)) for c in cands) if g is not None]
                        res, crash, shared = compose(kept) if kept else (None, None, False)
                        r = {"id": row["id"], "repeat": rep, "rate": p, "mode": mode, "faults": faults,
                             "rejected": sum(v.rejected.values()), **outcome(truth, res, crash), "shared": shared,
                             "source": None if res is None else res.source, "attempts": 0 if res is None else res.attempts,
                             "tokens": 0 if res is None else res.input_tokens + res.output_tokens,
                             "latency_ms": None if res is None else round(res.latency_ms, 1)}
                        append_jsonl(raw_path, r)
                        done.append(r)
    except StopExperiment as e:
        stopped = str(e)
        print(f"DỪNG SỚM: {stopped}", flush=True)
    return {"complete": stopped is None, "stopped": stopped, "llm_calls": guarded.calls, "fault_seed": FAULT_SEED,
            "sentences": len(rows), "repeats": repeats, "cells": aggregate_gloss(done), "by_fault": by_fault(done)}


def aggregate_gloss(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for p in RATES:
        for mode in MODES:
            rs = [d for d in done if d["rate"] == p and d["mode"] == mode]
            if not rs:
                continue
            n, hit = len(rs), [d for d in rs if d["faults"]]
            lat = [d["latency_ms"] for d in rs if d["latency_ms"] is not None]
            truth = sum(d["truth"] for d in rs)
            out.append({"rate": p, "mode": mode, "n": n, "with_fault": len(hit),
                        "dirty": rate(sum(d["dirty"] for d in rs), n), "crash": rate(sum(d["crash"] is not None for d in rs), n),
                        "exact": rate(sum(d["exact"] for d in rs), n),
                        "no_sentence": rate(sum(d["no_sentence"] for d in rs), n),
                        "fallback": rate(sum(d["source"] == "fallback" for d in rs), n),
                        "gloss_kept": rate(sum(d["matched"] for d in rs), truth),
                        "mean_attempts": sum(d["attempts"] for d in rs) / n, "tokens": sum(d["tokens"] for d in rs),
                        "latency_p50_ms": pct(lat, 0.5), "latency_p95_ms": pct(lat, 0.95)})
        on = {(d["id"], d["repeat"]): d["dirty"] for d in done if d["rate"] == p and d["mode"] == "on"}
        off = {(d["id"], d["repeat"]): d["dirty"] for d in done if d["rate"] == p and d["mode"] == "off"}
        if out and on.keys() == off.keys() and out[-1]["rate"] == p:
            a, b = sum(on[k] and not off[k] for k in on), sum(off[k] and not on[k] for k in on)
            out[-1]["paired_dirty"] = {"only_on": a, "only_off": b, "p_mcnemar": mcnemar_p(a, b)}
    return out


def by_fault(done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Câu có ĐÚNG một loại lỗi, ở tỷ lệ cao nhất: loại lỗi nào gây hậu quả gì."""
    out = []
    for f in GLOSS_FAULTS:
        for mode in MODES:
            rs = [d for d in done if d["rate"] == max(RATES) and d["mode"] == mode and set(d["faults"]) == {f}]
            if rs:
                out.append({"fault": f, "mode": mode, "n": len(rs), "dirty": sum(d["dirty"] for d in rs),
                            "crash": sum(d["crash"] is not None for d in rs), "exact": sum(d["exact"] for d in rs),
                            "fallback": sum(d["source"] == "fallback" for d in rs),
                            "crash_types": dict(Counter(d["crash"] for d in rs if d["crash"]))})
    return out


# ---- phần 2: keypoint --------------------------------------------------------------------------------------------
def corrupt_frame(raw: np.ndarray, fault: str) -> np.ndarray:
    """Một frame RAW (1605,) -> bản lỗi. Frame không có phần bị lỗi (vd. không thấy tay) giữ nguyên."""
    from backend.keypoints import layout as L

    out = raw.copy()
    hands = [s for s in (L.RAW_LEFT, L.RAW_RIGHT) if np.any(raw[s] != 0)]
    if fault in ("nan_hand", "far_hand", "shifted_hand"):
        for s in hands:
            h = out[s].reshape(-1, 3)                       # view: sửa thẳng vào out
            if fault == "nan_hand":
                h[:] = np.nan
            else:
                h[:, 0] += 8.0 if fault == "far_hand" else 0.15      # 0,15 bề rộng ảnh: lệch nhưng vẫn hợp lệ
    elif fault == "pose_collapse":
        pose = out[L.RAW_POSE].reshape(-1, 3)
        pose[:] = pose[11].copy()                           # cả người co về một điểm: không có thước đo để chuẩn hóa
    elif fault == "no_pose":
        out[L.RAW_POSE] = 0.0
    else:
        raise ValueError(fault)
    return out


def fault_plan(n: int, p: float, seed: int) -> dict[int, str]:
    """{chỉ số frame: loại lỗi}, theo đợt BURST frame liền, đúng ~p số frame. Tỷ lệ cao chứa các đợt của tỷ lệ thấp."""
    rng = np.random.default_rng(seed)
    blocks = rng.permutation(n // BURST)
    kinds = rng.integers(0, len(KP_FAULTS), size=len(blocks))
    out = {}
    for j in range(round(p * n / BURST)):
        for k in range(BURST):
            out[int(blocks[j]) * BURST + k] = KP_FAULTS[kinds[j]]
    return out


def run_keypoint(passes: int, bundle: Path, clips: list[Any] | None = None, predictor: Any = None) -> dict[str, Any]:
    from backend.keypoints.normalize import RawParts, join_raw, split_raw
    from backend.keypoints.validator import KeypointValidator
    from backend.recognition.bundle import load_bundle
    from backend.recognition.online import OnlineRecognizer
    from training.data import load_clips
    from training.latency import build_stream, score

    predictor = predictor or load_bundle(bundle)
    vocab = load_vocab().labels
    index = {g: i for i, g in enumerate(vocab)}
    clips = clips or [c for c in load_clips(sources=("qipedc",)) if c.gloss in set(predictor.labels)]
    raw, ts, signs, aspect = build_stream(clips, passes, np.random.default_rng(KP_SEED), augment=True)
    empty = join_raw(RawParts(None, None, None, None))
    cells = []
    for p in KP_RATES:
        plan_ = fault_plan(len(raw), p, KP_SEED + 1)
        frames = {i: corrupt_frame(raw[i], f) for i, f in plan_.items()}
        changed = {i for i, f in frames.items() if not np.array_equal(f, raw[i])}     # lỗi tay trên frame không có tay: không đổi gì
        for mode, enabled in MODES.items():
            validator, rec = KeypointValidator(enabled=enabled), OnlineRecognizer(predictor, aspect=aspect)
            emissions, crashes, caught = [], Counter(), 0
            for i, t in enumerate(ts):
                f = frames.get(i, raw[i])
                t_ms = int(round(t))
                try:                                        # đúng đường của LiveSession._on_frame
                    ok = validator.check(split_raw(f), t_ms, aspect) is not None
                    caught += (not ok) and i in changed
                    pred = rec.push(f if ok else empty, t_ms)
                except Exception as e:  # noqa: BLE001
                    crashes[type(e).__name__] += 1
                    continue
                if pred is not None:
                    emissions.append((t_ms, index[pred.gloss]))
            st = score(signs, emissions, 0.0)
            n, tp = len(signs), round(st["recall"] * len(signs))
            cells.append({"rate": p, "mode": mode, "frames": len(ts), "faulty_frames": len(changed), "caught_frames": int(caught),
                          "rejected_frames": validator.stats.rejected, "recall": rate(tp, n),
                          "false_per_100": 100 * (st["emissions"] - tp) / n, "f1": st["f1"], "emissions": st["emissions"],
                          "frame_crashes": sum(crashes.values()), "crash_types": dict(crashes)})
            print(f"  keypoint {p:.0%} {mode}: recall {st['recall']:.1%}, phát nhầm {cells[-1]['false_per_100']:.1f}/100", flush=True)
    return {"bundle": predictor.config.version, "clips": len(clips), "signs": len(signs), "fault_seed": KP_SEED + 1,
            "burst_frames": BURST, "cells": cells}


# ---- chạy --------------------------------------------------------------------------------------------------------
def plan(rows: list[dict[str, Any]], repeats: int) -> dict[str, Any]:
    """Đếm đầu vào LLM khác nhau (>= 2 gloss). Cận trên: đầu vào có gloss lỗi luôn tốn đủ 4 lần gọi."""
    clean: set[str] = set()
    faulty: set[str] = set()
    for rep in range(repeats):
        for row in rows:
            for p in RATES:
                cands, _ = inject(row, p, rep)
                for enabled in MODES.values():
                    v = GlossValidator(enabled=enabled)
                    kept = [g for g in (v.check(dict(c)) for c in cands) if g is not None]
                    if len(kept) >= 2:
                        (clean if all(GlossValidator().check(g.__dict__) for g in kept) else faulty).add(
                            repr([(g.gloss, g.confidence) for g in kept]))
    faulty -= clean
    return {"sentences": len(rows), "repeats": repeats, "clean_inputs": len(clean), "faulty_inputs": len(faulty),
            "calls_min": len(clean), "calls_max": 4 * (len(clean) + len(faulty)),
            "calls_expected": len(clean) + 4 * len(faulty)}


def main(argv: list[str] | None = None) -> int:
    from experiments.report import markdown_b

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--part", choices=("all", "gloss", "keypoint"), default="all")
    ap.add_argument("--limit", type=int, default=None, help="chỉ lấy N câu đầu (chạy thử)")
    ap.add_argument("--repeats", type=int, default=2, help="số lần bơm lỗi khác nhau trên mỗi câu")
    ap.add_argument("--passes", type=int, default=3, help="số lần lặp 30 video trong luồng keypoint")
    ap.add_argument("--bundle", type=Path, default=None, help="gói nhận dạng cho phần keypoint (mặc định: gói stable)")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    settings = get_settings()
    data = load()
    rows = data["sequences"][: args.limit]                  # gồm cả câu 1 gloss: gloss lỗi vẫn tới người dùng
    p = plan(rows, args.repeats)
    if args.plan:
        print(p)
        return 0
    meta = guard_backend(settings, args.allow_mock, NAME)
    meta.update(sequences=f"v{data['version']} seed {data['seed']}")
    payload: dict[str, Any] = {"plan": p, "gloss": None, "keypoint": None}
    raw = result_path(args.out, meta, "jsonl").with_name(result_path(args.out, meta, "x").stem + "_raw.jsonl")
    bundle: Path | None = None
    if args.part in ("all", "keypoint"):
        # Kiểm tra gói nhận dạng TRƯỚC phần gloss: nếu thiếu gói mà để phần gloss chạy xong mới ném lỗi thì các lần gọi
        # LLM đã tốn sẽ không có file kết quả .json/.md (models/ không commit, máy mới clone sẽ không có gói).
        from backend.release import bundle_path, load_release_config

        spec = load_release_config(settings.release_config_path).versions["stable"]
        bundle = args.bundle or bundle_path(settings, "stable", spec)
        if not (bundle / "bundle.json").is_file():
            print(f"Không thấy gói nhận dạng {bundle} (thiếu bundle.json). Thư mục models/ không commit: chép gói vào, "
                  f"chỉ định bằng --bundle, hoặc chỉ chạy phần LLM với --part gloss.", file=sys.stderr)
            return 2
    if args.part in ("all", "gloss"):
        payload["gloss"] = run_gloss(settings, rows, args.repeats, raw, args.max_calls or p["calls_max"])
    if bundle is not None:
        payload["keypoint"] = run_keypoint(args.passes, bundle)
    jp, mp = write_results(args.out, meta, payload, markdown_b(payload))
    if meta["warning"]:
        print(meta["warning"])
    print(markdown_b(payload))
    print(f"\nĐã ghi {jp} và {mp}")
    return 0 if (payload["gloss"] or {"complete": True})["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
