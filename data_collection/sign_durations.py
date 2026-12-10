"""Đo thời lượng ký của từng từ, gợi ý độ dài cửa sổ phủ ~95% số từ.

    python -m data_collection.sign_durations                       # 30 video tham chiếu QIPEDC
    python -m data_collection.sign_durations --source self         # dữ liệu tự quay (trung vị mỗi từ)
    python -m data_collection.sign_durations --md docs/sign_durations.md

Thời lượng = đoạn ký (backend.keypoints.window.signing_segment): thấy tay VÀ cổ tay đang
chuyển động. Đo theo timestamp nên đúng với cả video 23.976 và 29.97 FPS.
"""

from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from backend.keypoints.window import TARGET_FPS, WINDOW_FRAMES, segment_duration_ms, signing_segment
from backend.vocab import load_vocab
from data_collection.sample_io import DATA_RAW, iter_samples, load_sample

COVERAGE_GOAL = 0.95
CANDIDATE_WINDOWS = (30, 45, 60, 75, 80, 90)


def measure(root: Path, source: str) -> dict[str, list[dict[str, float]]]:
    """{gloss: [{video_s, sign_s, fps}, ...]}"""
    vocab = load_vocab()
    out: dict[str, list[dict[str, float]]] = defaultdict(list)
    for npy in iter_samples(root, source):
        raw, meta = load_sample(npy)
        if meta.gloss not in vocab:
            continue
        if source == "qipedc" and npy.stem != getattr(vocab.find(meta.gloss).qipedc, "id", None):
            continue  # chỉ video tham chiếu hiện hành của từ điển
        seg = signing_segment(raw, meta.timestamps_ms, meta.aspect)
        if seg is None:
            continue
        out[meta.gloss].append({
            "video_s": (meta.timestamps_ms[-1] - meta.timestamps_ms[0]) / 1000 + 1 / meta.fps,
            "sign_s": segment_duration_ms(meta.timestamps_ms, seg, meta.fps) / 1000,
            "fps": meta.fps,
        })
    return out


def report(per: dict[str, list[dict[str, float]]], source: str) -> str:
    vocab = load_vocab()
    lines = ["| gloss | nhóm | FPS gốc | dài video (s) | đoạn ký (s) | frame @30 FPS |", "|---|---|---|---|---|---|"]
    durs = []
    for e in vocab.glosses:
        rows = per.get(e.gloss)
        if not rows:
            lines.append(f"| {e.gloss} | {e.category} | - | - | - | - |")
            continue
        sign = float(np.median([r["sign_s"] for r in rows]))
        durs.append(sign)
        lines.append(f"| {e.gloss} | {e.category} | {rows[0]['fps']:.2f} | {np.median([r['video_s'] for r in rows]):.2f} "
                     f"| {sign:.2f} | {sign * TARGET_FPS:.0f} |")
    if not durs:
        return "Không có dữ liệu."
    d = np.array(durs)
    pct = {p: float(np.percentile(d, p)) for p in (50, 75, 90, 95, 100)}
    lines += ["", f"Phân bố thời lượng đoạn ký ({len(d)} từ, nguồn {source}):", "",
              "| phân vị | giây | frame @30 FPS |", "|---|---|---|"]
    lines += [f"| {'max' if p == 100 else f'p{p}'} | {v:.2f} | {v * TARGET_FPS:.0f} |" for p, v in pct.items()]
    lines += ["", "| cửa sổ (frame) | giây | % số từ nằm gọn |", "|---|---|---|"]
    for w in sorted({*CANDIDATE_WINDOWS, WINDOW_FRAMES}):
        mark = " ← đang dùng" if w == WINDOW_FRAMES else ""
        lines.append(f"| {w}{mark} | {w / TARGET_FPS:.2f} | {np.mean(d * TARGET_FPS <= w):.0%} |")
    need = math.ceil(np.quantile(d, COVERAGE_GOAL) * TARGET_FPS / 5) * 5
    lines += ["", f"Gợi ý: cửa sổ ≥ {need} frame để phủ {COVERAGE_GOAL:.0%} số từ (làm tròn lên bội số 5)."]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_RAW)
    ap.add_argument("--source", choices=("qipedc", "self"), default="qipedc")
    ap.add_argument("--md", type=Path, help="ghi bảng Markdown ra file")
    args = ap.parse_args(argv)
    text = report(measure(args.root, args.source), args.source)
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(f"# Thời lượng ký ({args.source})\n\n{text}\n", encoding="utf-8")
        print(f"Đã ghi {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
