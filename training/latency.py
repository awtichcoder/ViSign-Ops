"""Đo độ trễ "kết thúc ký → ra gloss", chọn stride và N.

    python -m training.latency                       # gói tốt nhất trong models/recognizer
    python -m training.latency --bundle models/recognizer/<version> --apply
    python -m training.latency --bundle ... --signer S03     # ĐO THẬT trên người ký không có trong train

Hai chế độ:
- mô phỏng (mặc định): luồng dựng từ clip val/QIPEDC có biến đổi hình học. Khi mô hình đã thấy chính các
  video này lúc train (bootstrap), kết quả lạc quan, chỉ dùng kiểm thử pipeline.
- đo thật (--signer): mẫu tự quay của người ký được giữ lại, KHÔNG tăng cường, mỗi mẫu một lần. Từ chối
  nếu người ký có trong `training.train_signers` của gói. Báo cáo ghi ra latency_<arch>_real.md.

Luồng mô phỏng: nối các clip (nghỉ → ký → nghỉ) liên tiếp như khi một người ký nhiều từ, xáo
thứ tự và biến đổi hình học nhẹ, rồi đưa từng frame qua OnlineRecognizer giống hệt khi chạy live.

Độ trễ của một từ = (thời điểm frame cuối của cửa sổ phát gloss) − (thời điểm kết thúc đoạn ký)
                   + thời gian xử lý MediaPipe 1 frame + đặc trưng + suy luận (đo trên máy này).
Có thể ÂM: mô hình nhận ra từ trước khi tay về hẳn tư thế nghỉ.

Chấm điểm mỗi từ: gloss phát ĐẦU TIÊN trong [đầu đoạn ký, đầu từ kế tiếp). Đúng nhãn thì tính là phát
hiện được; các gloss phát thêm hoặc sai là "phát nhầm". Chọn cấu hình F1 cao nhất mà p95 ≤ ngân sách.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.keypoints.window import TARGET_FPS, WINDOW_MS
from backend.recognition.bundle import (
    MODELS_DIR,
    Predictor,
    StreamParams,
    configure_inference_threads,
    load_bundle,
    update_bundle_config,
    write_json,
)
from backend.recognition.features import window_features
from backend.recognition.online import OnlineRecognizer, StabilityGate
from training.data import Clip, augment_raw, load_clips
from training.train import choose_split

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "docs" / "gd2"
STRIDES_MS = (100, 167, 267, 333)          # 3, 5, 8, 10 frame @30 FPS
N_STABLE = (1, 2, 3)
THRESHOLDS = (0.5, 0.6, 0.7, 0.8)
EARLY = (None, 0.9, 0.95)


def pick_bundle() -> Path:
    best, best_f1 = None, -1.0
    for cfg_path in MODELS_DIR.glob("*/bundle.json"):
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        f1 = (cfg.get("metrics", {}).get("val") or {}).get("chung", {}).get("macro_f1") or 0.0
        if f1 > best_f1:
            best, best_f1 = cfg_path.parent, f1
    if best is None:
        raise SystemExit("Chưa có gói mô hình. Chạy python -m training.train trước.")
    return best


def build_stream(clips: list[Clip], passes: int, rng: np.random.Generator, augment: bool = True,  # noqa: ANN201
                 sources: list[int] | None = None):
    """-> raw (N,1605), ts (N,), danh sách từ [(nhãn, đầu, cuối)], aspect. sources (nếu có): nối thêm chỉ số mẫu của từng từ."""
    aspect = clips[0].aspect
    raws, tss, signs = [], [], []
    offset = 0.0
    for _ in range(passes):
        for i in rng.permutation(len(clips)):
            c = clips[i]
            if sources is not None:
                sources.append(int(i))
            t = c.ts - c.ts[0] + offset
            raws.append(augment_raw(c.raw, rng, c.aspect) if augment else c.raw)
            tss.append(t)
            signs.append((c.label, c.seg[0] - c.ts[0] + offset, c.seg[1] - c.ts[0] + offset))
            offset = float(t[-1]) + 1000.0 / TARGET_FPS
    return np.concatenate(raws), np.concatenate(tss), signs, aspect


def run_windows(predictor: Predictor, raw: np.ndarray, ts: np.ndarray, stride_ms: int, aspect: float) -> list[tuple[int, np.ndarray]]:
    rec = OnlineRecognizer(predictor, StreamParams(stride_ms=stride_ms, n_stable=1, threshold=0.0), aspect=aspect)
    rec.window_log = []
    for frame, t in zip(raw, ts):
        rec.push(frame, int(round(t)))
    return rec.window_log


def score(signs: list[tuple[int, float, float]], emissions: list[tuple[int, int]], delay_ms: float) -> dict[str, Any]:
    lat, correct, wrong_first, extra = [], 0, 0, 0
    starts = [a for _, a, _ in signs] + [float("inf")]
    early_false = sum(1 for t, _ in emissions if t < starts[0])
    j = 0
    for i, (label, a, b) in enumerate(signs):
        while j < len(emissions) and emissions[j][0] < a:
            j += 1
        group = []
        while j < len(emissions) and emissions[j][0] < starts[i + 1]:
            group.append(emissions[j])
            j += 1
        if not group:
            continue
        t, k = group[0]
        if k == label:
            correct += 1
            lat.append(t - b + delay_ms)
        else:
            wrong_first += 1
        extra += len(group) - 1
    total = len(emissions)
    recall = correct / len(signs)
    precision = correct / total if total else 0.0
    return {
        "recall": recall, "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "wrong_first": wrong_first, "extra": extra + early_false, "emissions": total,
        "p50_ms": float(np.percentile(lat, 50)) if lat else None,
        "p95_ms": float(np.percentile(lat, 95)) if lat else None,
        "max_ms": float(np.max(lat)) if lat else None,
    }


def measure_delays(predictor: Predictor, clip: Clip) -> dict[str, float]:
    """Thời gian xử lý trên máy này: MediaPipe 1 frame (640×480), đặc trưng 1 cửa sổ, suy luận 1 cửa sổ."""
    from data_collection.download_references import DEFAULT_OUT
    from data_collection.extractor import HolisticExtractor

    # mẫu tự quay không có video (chỉ lưu keypoint) -> đo trên một video tham chiếu, thu nhỏ về 640×480
    video = next(iter(sorted((DEFAULT_OUT / "videos").glob("*.mp4"))), None)
    if video is None:
        raise SystemExit("Cần video tham chiếu để đo MediaPipe: chạy data_collection.download_references")
    cap = cv2.VideoCapture(str(video))
    frames = []
    while len(frames) < 90:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (640, 480)))
    cap.release()
    mp_ms = []
    with HolisticExtractor() as ex:
        for i, f in enumerate(frames):
            t0 = time.perf_counter()
            ex.process(f, i * 33)
            mp_ms.append((time.perf_counter() - t0) * 1000)
    feat_ms = []
    for _ in range(50):
        t0 = time.perf_counter()
        window_features(clip.raw, clip.ts, clip.aspect, span_ms=(clip.ts[-1] - WINDOW_MS, clip.ts[-1]))
        feat_ms.append((time.perf_counter() - t0) * 1000)
    return {"mediapipe_ms": float(np.median(mp_ms[10:])), "feature_ms": float(np.median(feat_ms)),
            "infer_ms": predictor.time_inference_ms()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path)
    ap.add_argument("--passes", type=int, default=3, help="số lần lặp toàn bộ clip trong luồng")
    ap.add_argument("--budget-ms", type=float, default=1500.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--apply", action="store_true", help="ghi cấu hình đã chọn vào bundle.json")
    ap.add_argument("--stride-ms", type=int, help="chốt stride, chỉ dò ngưỡng/chấp nhận sớm")
    ap.add_argument("--n-stable", type=int, help="chốt N, chỉ dò ngưỡng/chấp nhận sớm")
    ap.add_argument("--signer", action="append", help="đo thật trên mẫu tự quay của người ký này (không có trong train)")
    args = ap.parse_args(argv)

    configure_inference_threads()
    folder = args.bundle or pick_bundle()
    predictor = load_bundle(folder)
    mode = predictor.config.training.get("mode", "?")
    real = bool(args.signer)
    if real:
        leaked = sorted(set(args.signer) & set(predictor.config.training.get("train_signers", [])))
        if leaked:
            raise SystemExit(f"Người ký {leaked} có trong tập train của gói này: không phải đo trên người lạ.")
    clips = load_clips()
    if real:
        test_clips = [c for c in clips if c.source == "self" and c.signer in args.signer]
        if not test_clips:
            raise SystemExit(f"Không có mẫu tự quay của {args.signer} trong data/raw/self.")
    else:
        _, _, val_clips, unseen = choose_split(clips, None)
        test_clips = unseen or val_clips
    test_clips = [c for c in test_clips if abs(c.aspect - test_clips[0].aspect) < 1e-3]
    rng = np.random.default_rng(args.seed)
    passes = 1 if real else args.passes
    raw, ts, signs, aspect = build_stream(test_clips, passes, rng, augment=not real)
    kind = f"ĐO THẬT, người ký {', '.join(args.signer)} (không có trong train)" if real else "mô phỏng"
    delays = measure_delays(predictor, test_clips[0])
    delay = delays["mediapipe_ms"] + delays["feature_ms"] + delays["infer_ms"]
    print(f"Gói {predictor.config.version} (chế độ {mode}); luồng {len(signs)} từ, {ts[-1] / 1000:.0f} s; "
          f"trễ xử lý {delay:.0f} ms ({', '.join(f'{k} {v:.1f}' for k, v in delays.items())})")

    rows = []
    for stride in STRIDES_MS:
        log = run_windows(predictor, raw, ts, stride, aspect)
        for n, thr, early in itertools.product(N_STABLE, THRESHOLDS, EARLY):
            if early is not None and early <= thr:
                continue
            gate = StabilityGate(StreamParams(stride_ms=stride, n_stable=n, threshold=thr, early_threshold=early),
                                 predictor.blank_index)
            emissions = [(t, d[0]) for t, p in log if (d := gate.update(p)) is not None]
            rows.append({"stride_ms": stride, "n_stable": n, "threshold": thr, "early": early,
                         "cpu_pct": (delays["feature_ms"] + delays["infer_ms"]) / stride * 100,
                         **score(signs, emissions, delay)})

    fixed = [r for r in rows if (args.stride_ms is None or r["stride_ms"] == args.stride_ms)
             and (args.n_stable is None or r["n_stable"] == args.n_stable)]
    if not fixed:
        raise SystemExit("--stride-ms/--n-stable không nằm trong lưới dò")
    ok = [r for r in fixed if r["p95_ms"] is not None and r["p95_ms"] <= args.budget_ms]
    pool = ok or fixed
    # hòa F1 (cùng trong ngân sách) -> ưu tiên ngưỡng chặt hơn: an toàn hơn khi gặp người ký lạ, rồi mới tới p95
    best = max(pool, key=lambda r: (round(r["f1"], 3), r["threshold"], -(r["p95_ms"] or 1e9), r["stride_ms"]))

    def fmt(r: dict[str, Any]) -> str:
        e = "-" if r["early"] is None else f"{r['early']:.2f}"
        p50 = "-" if r["p50_ms"] is None else f"{r['p50_ms']:.0f}"
        p95 = "-" if r["p95_ms"] is None else f"{r['p95_ms']:.0f}"
        return (f"| {r['stride_ms']} ({r['stride_ms'] * TARGET_FPS / 1000:.0f}) | {r['n_stable']} | {r['threshold']:.2f} | {e} "
                f"| {p50} | {p95} | {r['recall']:.1%} | {r['precision']:.1%} | {r['wrong_first'] + r['extra']} | {r['cpu_pct']:.0f}% |")

    head = ["| stride ms (frame) | N | ngưỡng | sớm | p50 ms | p95 ms | phát hiện | chính xác | phát nhầm | CPU suy luận |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    lines = [f"Gói `{predictor.config.version}` (chế độ **{mode}**), {kind}. Luồng {len(signs)} lượt ký "
             f"({len(test_clips)} clip × {passes}), {ts[-1] / 1000:.0f} s.",
             f"Trễ xử lý cộng thêm mỗi gloss: MediaPipe {delays['mediapipe_ms']:.1f} ms + đặc trưng "
             f"{delays['feature_ms']:.1f} ms + suy luận {delays['infer_ms']:.1f} ms = {delay:.0f} ms.", "",
             f"**Cấu hình chọn** (F1 cao nhất với p95 ≤ {args.budget_ms:.0f} ms, hòa thì ngưỡng chặt hơn"
             + (f", chốt stride {args.stride_ms} ms" if args.stride_ms else "")
             + (f", N = {args.n_stable}" if args.n_stable else "") + "):", "", *head, fmt(best), "",
             f"Cận trên thiết kế (mô hình chỉ nhận ra khi cửa sổ đã chứa TRỌN đoạn ký): N × stride + trễ xử lý = "
             f"{best['n_stable']} × {best['stride_ms']} + {delay:.0f} = {best['n_stable'] * best['stride_ms'] + delay:.0f} ms.", "",
             f"Ảnh hưởng của stride và N (ngưỡng {best['threshold']:.2f}, sớm = {best['early']}):", "", *head]
    for stride, n in itertools.product(STRIDES_MS, N_STABLE):
        r = next(x for x in rows if x["stride_ms"] == stride and x["n_stable"] == n
                 and x["threshold"] == best["threshold"] and x["early"] == best["early"])
        lines.append(fmt(r))
    lines += ["", f"Ảnh hưởng của chấp nhận sớm (stride {best['stride_ms']}, N {best['n_stable']}):", "", *head]
    for r in rows:
        if r["stride_ms"] == best["stride_ms"] and r["n_stable"] == best["n_stable"] and r["threshold"] == best["threshold"]:
            lines.append(fmt(r))
    if not ok:
        lines += ["", f"⚠ Không cấu hình nào đạt p95 ≤ {args.budget_ms:.0f} ms."]
    text = "\n".join(lines)
    print("\n" + text)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    name = f"latency_{predictor.config.arch}" + ("_real" if real else "")
    (REPORT_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    write_json(REPORT_DIR / f"{name}.json", {"bundle": predictor.config.version, "delays": delays, "best": best, "rows": rows})
    if args.apply:
        params = StreamParams(stride_ms=best["stride_ms"], n_stable=best["n_stable"], threshold=best["threshold"],
                              early_threshold=best["early"])
        update_bundle_config(folder, stream=params,
                             metrics={**predictor.config.metrics, "latency": {k: best[k] for k in
                                      ("p50_ms", "p95_ms", "recall", "precision", "f1")}})
        print(f"Đã ghi tham số cửa sổ trượt vào {folder / 'bundle.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
