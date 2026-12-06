"""Thống kê + kiểm tra toàn vẹn dữ liệu đã thu.

    python -m data_collection.stats
    python -m data_collection.stats --target 40 --md docs/data_stats.md
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from backend.keypoints import layout as L
from backend.vocab import load_vocab
from data_collection.sample_io import DATA_RAW, iter_samples, load_sample


def collect(root: Path) -> tuple[dict[str, dict[str, object]], list[str]]:
    per: dict[str, dict[str, object]] = defaultdict(
        lambda: {"self": defaultdict(int), "qipedc": 0, "valid": [], "hand": []}
    )
    problems: list[str] = []
    for npy in iter_samples(root):
        try:
            raw, meta = load_sample(npy)
        except Exception as e:  # noqa: BLE001 — báo lỗi file hỏng, không dừng
            problems.append(f"{npy}: không đọc được ({e})")
            continue
        if raw.shape != (meta.n_frames, L.RAW_DIM):
            problems.append(f"{npy}: shape {raw.shape} ≠ ({meta.n_frames}, {L.RAW_DIM})")
        if not np.all(np.isfinite(raw)):
            problems.append(f"{npy}: có NaN/Inf")
        if meta.slug != npy.parent.name:
            problems.append(f"{npy}: slug trong meta '{meta.slug}' ≠ thư mục")
        d = per[meta.gloss]
        if meta.source == "self":
            d["self"][meta.signer_id] += 1  # type: ignore[index]
        else:
            d["qipedc"] += 1  # type: ignore[operator]
        d["valid"].append(meta.valid_ratio)  # type: ignore[union-attr]
        d["hand"].append(meta.hand_ratio)  # type: ignore[union-attr]
    return per, problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=DATA_RAW)
    ap.add_argument("--target", type=int, default=40, help="mục tiêu mẫu tự quay mỗi gloss (tổng)")
    ap.add_argument("--md", type=Path, help="ghi bảng Markdown ra file")
    args = ap.parse_args(argv)

    vocab = load_vocab()
    per, problems = collect(args.root)
    signers = sorted({s for d in per.values() for s in d["self"]})  # type: ignore[union-attr]
    header = ["id", "gloss", "tự quay", *signers, "QIPEDC", "% frame hợp lệ", "% frame có tay", "trạng thái"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    tot_self = tot_sc = 0
    for e in vocab.glosses:
        d = per.get(e.gloss, {"self": {}, "qipedc": 0, "valid": [], "hand": []})
        n_self = sum(d["self"].values())  # type: ignore[union-attr]
        tot_self += n_self
        tot_sc += d["qipedc"]  # type: ignore[operator]
        v = f"{np.mean(d['valid']):.0%}" if d["valid"] else "-"
        hnd = f"{np.mean(d['hand']):.0%}" if d["hand"] else "-"
        status = "đủ" if n_self >= args.target else f"thiếu {args.target - n_self}"
        cols = [str(e.id), e.gloss, str(n_self), *(str(d["self"].get(s, 0)) for s in signers),  # type: ignore[union-attr]
                str(d["qipedc"]), v, hnd, status]
        lines.append("| " + " | ".join(cols) + " |")
    unknown = sorted(set(per) - set(vocab.labels))
    summary = (f"\nTổng: {tot_self} mẫu tự quay ({len(signers)} người), {tot_sc} mẫu QIPEDC, "
               f"{sum(1 for e in vocab.glosses if sum(per.get(e.gloss, {'self': {}})['self'].values()) >= args.target)}"  # type: ignore[union-attr]
               f"/{len(vocab)} gloss đủ {args.target} mẫu.")
    text = "\n".join(lines) + summary
    print(text)
    if unknown:
        print(f"CẢNH BÁO: gloss không có trong từ điển: {unknown}")
    if problems:
        print(f"\n{len(problems)} vấn đề toàn vẹn:")
        for p in problems[:30]:
            print("  -", p)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("# Thống kê dữ liệu\n\n" + text + "\n", encoding="utf-8")
        print(f"Đã ghi {args.md}")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
