"""Đo độ giống nhau giữa các động tác tham chiếu (DTW trên keypoint) để chọn từ dễ phân biệt.

Đặc trưng mỗi frame (sau chuẩn hóa vai): khuỷu + cổ tay (pose 13–16, x/y), và với mỗi tay
hình dạng bàn tay (21 điểm so với cổ tay, ×3) + vị trí cổ tay. Chỉ lấy đoạn có tay
(bỏ đoạn nghỉ đầu/cuối của video QIPEDC), lấy mẫu lại về 30 frame, rồi tính DTW.
Khoảng cách nhỏ nghĩa là hai động tác giống nhau, mô hình dễ nhầm.

    python -m data_collection.compare_signs                 # các từ trong vocab (data/raw/qipedc)
    python -m data_collection.compare_signs --top 15 --md docs/sign_similarity.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.normalize import hands_present, normalize_raw_sequence
from backend.vocab import load_vocab
from data_collection.sample_io import DATA_RAW, load_sample

ARM_POINTS = (13, 14, 15, 16)   # khuỷu trái/phải, cổ tay trái/phải
HAND_SHAPE_WEIGHT = 3.0


def motion_signature(raw: np.ndarray, aspect: float, n: int = 30) -> tuple[np.ndarray | None, int]:
    """(T, 1605) -> (n, D) đặc trưng chuyển động của đoạn có tay, và số frame của đoạn đó."""
    feat, valid = normalize_raw_sequence(raw, aspect)
    idx = np.flatnonzero(hands_present(raw).any(axis=1) & valid)
    if len(idx) < 3:
        return None, len(idx)
    f = feat[idx[0]: idx[-1] + 1]
    t = len(f)
    arm = f[:, L.FEAT_POSE].reshape(t, -1, 3)[:, list(ARM_POINTS), :2].reshape(t, -1)

    def hand(block: slice) -> np.ndarray:
        h = f[:, block].reshape(t, L.HAND_N, 3)[:, :, :2]
        present = (np.abs(h).sum(axis=(1, 2)) > 0)[:, None]
        shape = (h - h[:, :1]).reshape(t, -1) * HAND_SHAPE_WEIGHT
        return np.concatenate([shape, h[:, 0]], axis=1) * present

    x = np.concatenate([arm, hand(L.FEAT_LEFT), hand(L.FEAT_RIGHT)], axis=1)
    grid = np.linspace(0, t - 1, n)
    x = np.stack([np.interp(grid, np.arange(t), x[:, j]) for j in range(x.shape[1])], axis=1)
    return x, t


def dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    """DTW chuẩn hóa theo độ dài đường đi (n + m)."""
    n, m = len(a), len(b)
    cost = np.linalg.norm(a[:, None] - b[None], axis=2)
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_RAW / "qipedc")
    ap.add_argument("--top", type=int, default=10, help="số cặp giống nhau nhất cần in")
    ap.add_argument("--md", type=Path, help="ghi kết quả Markdown")
    args = ap.parse_args(argv)

    vocab = load_vocab()
    sigs: dict[str, np.ndarray] = {}
    lines = ["| gloss | mã QIPEDC | vùng | frame có tay | gần nhất | DTW |", "|---|---|---|---|---|---|"]
    lengths: dict[str, int] = {}
    for e in vocab.glosses:
        npy = args.root / e.slug / f"{e.qipedc.id}.npy"
        if not npy.exists():
            print(f"  ! thiếu {npy} — chạy download_references + extract_videos trước")
            continue
        raw, meta = load_sample(npy)
        sig, lengths[e.gloss] = motion_signature(raw, meta.aspect)
        if sig is not None:
            sigs[e.gloss] = sig
    names = list(sigs)
    dist = np.full((len(names), len(names)), np.nan)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dist[i, j] = dist[j, i] = dtw_distance(sigs[names[i]], sigs[names[j]])

    for i, g in enumerate(names):
        j = int(np.nanargmin(dist[i]))
        e = vocab.find(g)
        lines.append(f"| {g} | {e.qipedc.id} | {e.qipedc.region} | {lengths[g]} | {names[j]} | {dist[i, j]:.2f} |")
    pairs = sorted((dist[i, j], names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names)))
    tri = dist[np.triu_indices(len(names), 1)]
    summary = [f"\n{len(names)} từ, DTW giữa các cặp: trung vị {np.median(tri):.2f}, nhỏ nhất {tri.min():.2f}",
               f"\n{args.top} cặp giống nhau nhất (dễ nhầm):"]
    summary += [f"- {a} ↔ {b}: {d:.2f}" for d, a, b in pairs[: args.top]]
    text = "\n".join(lines + summary)
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("# Độ giống nhau giữa các động tác tham chiếu\n\n" + text + "\n", encoding="utf-8")
        print(f"Đã ghi {args.md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
