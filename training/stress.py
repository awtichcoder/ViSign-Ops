"""Kiểm tra chịu nhiễu: đánh giá các gói mô hình khi tăng cường mạnh dần (1×, 1.5×, 2×, 2.5× mức huấn luyện).

    python -m training.stress

Khi val đã bão hòa (chế độ bootstrap, cả hai kiến trúc 100%), bài này cho biết kiến trúc nào giữ được độ
chính xác khi người ký lệch khỏi video mẫu nhiều hơn: xoay, co giãn, đổi cỡ tay, nhiễu, mất tay lâu hơn.
Đây vẫn KHÔNG phải đánh giá trên người ký thật, chỉ là so sánh độ bền tương đối giữa hai kiến trúc.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from backend.recognition.bundle import MODELS_DIR, load_bundle, write_json
from backend.vocab import load_vocab
from training.data import AugmentConfig, build_set, load_clips
from training.evaluate import WATCH_PAIRS, evaluate
from training.train import REPORT_DIR, choose_split

LEVELS = (1.0, 1.5, 2.0, 2.5)
FPS_MODES = {"gốc": 0.0, "8–15 FPS": 1.0}     # FPS đầu vào: giữ nguyên, hoặc luôn giảm mẫu như live
# Nhiễu MediaPipe THẬT (training.data.MP_NOISE, đo bằng tools.noise_floor), thêm trên mức 1×. Nhiễu Gauss của
# augmentation (0.01 vai/trục) không có các cú "nhảy" cả bàn tay ~0.12 vai mà MediaPipe thật có.
MP_LEVELS = (1.0, 2.0)


def scaled(k: float, fps_p: float = 0.0, mp: float = 0.0) -> AugmentConfig:
    """Augmentation mức k (k=1: như lúc huấn luyện), FPS đầu vào và nhiễu MediaPipe thật (luôn áp dụng nếu mp > 0)."""
    base = AugmentConfig()
    return replace(base, rot_deg=base.rot_deg * k, scale=base.scale * k, shift=base.shift * k,
                   hand_scale=base.hand_scale * k, noise=base.noise * k,
                   hand_drop_p=min(0.9, base.hand_drop_p * k), hand_drop_max=int(round(base.hand_drop_max * k)),
                   fps_p=fps_p, mp_noise=mp, mp_noise_p=1.0 if mp > 0 else 0.0)


def stress_levels() -> list[tuple[float, float]]:
    """(mức augmentation, mức nhiễu MediaPipe thật)."""
    return [(k, 0.0) for k in LEVELS] + [(1.0, m) for m in MP_LEVELS]


def to_bundle_space(y: np.ndarray, vocab_labels: list[str], vocab_blank: int,
                    bundle_labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Nhãn cửa sổ theo id từ điển (blank = vocab_blank) -> chỉ số lớp của gói (blank = lớp cuối của gói).

    Gói cũ không có lớp mới (ví dụ ILY) thì bỏ các cửa sổ đó. -> (nhãn mới, mặt nạ cửa sổ giữ lại)."""
    blank = len(bundle_labels) - 1
    index = {g: i for i, g in enumerate(bundle_labels[:-1])}
    mapped = np.array([blank if v == vocab_blank else index.get(vocab_labels[v], -1) for v in y], dtype=np.int64)
    keep = mapped >= 0
    return mapped[keep], keep


def latest_bundles() -> list[Path]:
    """Gói mới nhất của mỗi kiến trúc."""
    best: dict[str, tuple[str, Path]] = {}
    for p in MODELS_DIR.glob("*/bundle.json"):
        cfg = json.loads(p.read_text(encoding="utf-8"))
        if cfg["arch"] not in best or cfg["created_at"] > best[cfg["arch"]][0]:
            best[cfg["arch"]] = (cfg["created_at"], p.parent)
    return [v[1] for _, v in sorted(best.items())]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, action="append")
    ap.add_argument("--n-per-class", type=int, default=40)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args(argv)

    folders = args.bundle or latest_bundles()
    predictors = [load_bundle(f) for f in folders]
    vocab_labels = load_vocab().labels
    blank = len(vocab_labels)         # nhãn tập theo từ điển hiện hành; đổi sang không gian lớp của từng gói khi chấm
    _, _, val_clips, _ = choose_split(load_clips(), None)
    sets = {(k, mp, f): build_set(val_clips, args.n_per_class, blank, np.random.default_rng(args.seed),
                                  aug=scaled(k, fp, mp))
            for f, fp in FPS_MODES.items() for k, mp in stress_levels()}

    rows, out = [], {}

    def pct(x: float | None) -> str:
        return "–" if x is None else f"{x:.1%}"

    for pr in predictors:
        for (k, mp, fmode), (x, y) in sets.items():
            yb, keep = to_bundle_space(y, vocab_labels, blank, pr.labels)
            pred = pr.predict_proba(x[keep]).argmax(axis=1)
            rep = evaluate(yb, pred, pr.blank_index, labels=pr.labels[:-1])
            pairs = {f"{a} ↔ {b}": rep["watch_pairs"][f"{a} → {b}"]["rate"] + rep["watch_pairs"][f"{b} → {a}"]["rate"]
                     for a, b in WATCH_PAIRS}
            out.setdefault(pr.config.version, {})[f"{k}|{mp}|{fmode}"] = {kk: v for kk, v in rep.items()
                                                                         if kk != "confusion"}
            top = ", ".join(f"{c['true']}→{c['pred']} ×{c['count']}" for c in rep["top_confusions"][:3]) or "-"
            rows.append(f"| {pr.config.version} | {fmode} | {k:g}× | {f'{mp:g}×' if mp else '–'} | {rep['chung']['accuracy']:.1%} | {rep['chung']['macro_f1']:.1%} "
                        f"| {rep['VSL']['accuracy']:.1%} | {rep['số đếm']['accuracy']:.1%} | {rep['từ thường']['accuracy']:.1%} "
                        f"| {pct(rep['asl_extra']['accuracy'])} | {rep['blank_recall']:.1%} "
                        f"| {' / '.join(f'{v / 2:.1%}' for v in pairs.values())} | {top} |")

    lines = ["Tập: " + ", ".join(f"`{p.config.version}`" for p in predictors) + f". {args.n_per_class} cửa sổ/gloss mỗi mức.",
             "Mức 1× = tăng cường lúc huấn luyện (xoay 12°, co giãn 12%, dịch 0.1 vai, cỡ tay 12%, nhiễu 0.01, mất tay ≤ 8 frame).", "",
             "FPS đầu vào `8–15 FPS` = chuỗi gốc luôn bị giảm mẫu ngẫu nhiên 8–15 FPS (bước lệch ±20%) rồi nội suy "
             "lại 80 frame, giống live.", "",
             "`acc 30 từ VSL` chỉ tính cửa sổ của 30 từ VSL; `acc ILY` chỉ tính cửa sổ ILY (ký hiệu ASL, nhóm asl_extra; "
             "`–` = gói không có lớp ILY). Gói cũ không có lớp ILY được chấm trên đúng các lớp của nó (bỏ cửa sổ ILY).", "",
             "Cột `nhiễu MediaPipe thật` = thêm nhiễu kiểu MediaPipe đo được (tools.noise_floor: dao động thường, cú "
             "\"nhảy\" cả bàn tay ~0.12 vai ở ~2% frame, mất tay ngắn ~3% frame) trên mức 1×; 2× = gấp đôi biên độ "
             "dao động và tần suất nhảy/mất tay.", "",
             "| gói | FPS đầu vào | mức augmentation | nhiễu MediaPipe thật | acc (mọi lớp) | macro-F1 | acc 30 từ VSL | acc số đếm | acc từ thường | acc ILY | blank đúng | nhầm bố↔hiểu / em trai↔hiểu (TB 2 chiều) | nhầm nhiều nhất |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|", *rows]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "stress.md").write_text(text + "\n", encoding="utf-8")
    write_json(REPORT_DIR / "stress.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
