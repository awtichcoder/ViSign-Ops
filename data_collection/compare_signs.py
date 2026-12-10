"""Đo độ giống nhau giữa các động tác tham chiếu (DTW trên keypoint) để chọn từ dễ phân biệt.

Đặc trưng mỗi frame (sau chuẩn hóa vai): khuỷu + cổ tay (pose 13–16, x/y), và với mỗi tay
hình dạng bàn tay (21 điểm so với cổ tay, ×3) + vị trí cổ tay. Chỉ lấy đoạn ký
(window.signing_segment: thấy tay và đang chuyển động), lấy mẫu lại về 30 điểm, rồi tính DTW.
Khoảng cách nhỏ nghĩa là hai động tác giống nhau, mô hình dễ nhầm.

Ngưỡng chấp nhận từ mới: DTW tới mọi từ khác ≥ ACCEPT_DTW (1.0). Ngưỡng này lớn hơn mọi
khoảng cách láng giềng gần nhất trong nhóm số đếm (0.66–0.89), tức từ mới không được
dễ nhầm như các cặp số. Các cặp số thì vẫn phải giữ.

    python -m data_collection.compare_signs                 # các từ trong vocab (data/raw/qipedc)
    python -m data_collection.compare_signs --top 15 --md docs/sign_similarity.md
    python -m data_collection.compare_signs --extra data/raw/candidates   # thêm ứng viên ngoài vocab
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.normalize import normalize_raw_sequence
from backend.keypoints.window import signing_segment
from backend.vocab import load_vocab
from data_collection.sample_io import DATA_RAW, iter_samples, load_sample

ARM_POINTS = (13, 14, 15, 16)   # khuỷu trái/phải, cổ tay trái/phải
HAND_SHAPE_WEIGHT = 3.0
ACCEPT_DTW = 1.0


def motion_signature(raw: np.ndarray, timestamps_ms: list[int], aspect: float, n: int = 30) -> np.ndarray | None:
    """(T, 1605) -> (n, D) đặc trưng chuyển động của đoạn ký."""
    seg = signing_segment(raw, timestamps_ms, aspect)
    if seg is None or seg[1] - seg[0] < 2:
        return None
    feat, _ = normalize_raw_sequence(raw, aspect)
    f = feat[seg[0]: seg[1] + 1]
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
    return x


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
    ap.add_argument("--extra", type=Path, help="thư mục mẫu ứng viên (<slug>/<mã>.npy), so với các từ trong vocab")
    ap.add_argument("--top", type=int, default=10, help="số cặp giống nhau nhất cần in")
    ap.add_argument("--md", type=Path, help="ghi kết quả Markdown")
    args = ap.parse_args(argv)

    vocab = load_vocab()
    sigs: dict[str, np.ndarray] = {}
    info: dict[str, str] = {}
    for e in vocab.with_qipedc:
        npy = args.root / e.slug / f"{e.qipedc.id}.npy"
        if not npy.exists():
            print(f"  ! thiếu {npy} — chạy download_references + extract_videos trước")
            continue
        raw, meta = load_sample(npy)
        sig = motion_signature(raw, meta.timestamps_ms, meta.aspect)
        if sig is not None:
            sigs[e.gloss], info[e.gloss] = sig, f"{e.qipedc.id} | {e.qipedc.region}"
    extra: list[str] = []
    if args.extra:
        for npy in iter_samples(args.extra.parent, args.extra.name):
            raw, meta = load_sample(npy)
            name = f"[ứng viên] {meta.gloss}"
            sig = motion_signature(raw, meta.timestamps_ms, meta.aspect)
            if sig is not None:
                sigs[name], info[name] = sig, f"{npy.stem} | -"
                extra.append(name)

    names = list(sigs)
    dist = np.full((len(names), len(names)), np.nan)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            dist[i, j] = dist[j, i] = dtw_distance(sigs[names[i]], sigs[names[j]])
    vocab_idx = [i for i, g in enumerate(names) if g not in extra]

    lines = ["| gloss | mã QIPEDC | vùng | gần nhất | DTW | 2 từ gần nhất tiếp theo |", "|---|---|---|---|---|---|"]
    for i, g in enumerate(names):
        cols = vocab_idx if g in extra else [j for j in vocab_idx if j != i]
        order = sorted(cols, key=lambda j: dist[i, j])
        near = ", ".join(f"{names[j]} {dist[i, j]:.2f}" for j in order[1:3])
        flag = " ⚠" if dist[i, order[0]] < ACCEPT_DTW else ""
        lines.append(f"| {g} | {info[g]} | {names[order[0]]} | {dist[i, order[0]]:.2f}{flag} | {near} |")
    tri = dist[np.ix_(vocab_idx, vocab_idx)][np.triu_indices(len(vocab_idx), 1)]
    pairs = sorted((dist[i, j], names[i], names[j]) for a, i in enumerate(vocab_idx) for j in vocab_idx[a + 1:])
    summary = [f"\n{len(vocab_idx)} từ, DTW giữa các cặp: trung vị {np.median(tri):.2f}, nhỏ nhất {tri.min():.2f}. "
               f"⚠ = dưới ngưỡng chấp nhận {ACCEPT_DTW}",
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
