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
from training.data import AugmentConfig, build_set, load_clips
from training.evaluate import WATCH_PAIRS, evaluate
from training.train import REPORT_DIR, choose_split

LEVELS = (1.0, 1.5, 2.0, 2.5)


def scaled(k: float) -> AugmentConfig:
    base = AugmentConfig()
    return replace(base, rot_deg=base.rot_deg * k, scale=base.scale * k, shift=base.shift * k,
                   hand_scale=base.hand_scale * k, noise=base.noise * k,
                   hand_drop_p=min(0.9, base.hand_drop_p * k), hand_drop_max=int(round(base.hand_drop_max * k)))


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
    blank = predictors[0].blank_index
    _, _, val_clips, _ = choose_split(load_clips(), None)
    sets = {k: build_set(val_clips, args.n_per_class, blank, np.random.default_rng(args.seed), aug=scaled(k))
            for k in LEVELS}

    rows, out = [], {}
    for pr in predictors:
        for k, (x, y) in sets.items():
            pred = pr.predict_proba(x).argmax(axis=1)
            rep = evaluate(y, pred, blank)
            pairs = {f"{a} ↔ {b}": rep["watch_pairs"][f"{a} → {b}"]["rate"] + rep["watch_pairs"][f"{b} → {a}"]["rate"]
                     for a, b in WATCH_PAIRS}
            out.setdefault(pr.config.version, {})[str(k)] = {kk: v for kk, v in rep.items() if kk != "confusion"}
            top = ", ".join(f"{c['true']}→{c['pred']} ×{c['count']}" for c in rep["top_confusions"][:3]) or "-"
            rows.append(f"| {pr.config.arch} | {k:g}× | {rep['chung']['accuracy']:.1%} | {rep['chung']['macro_f1']:.1%} "
                        f"| {rep['số đếm']['accuracy']:.1%} | {rep['từ thường']['accuracy']:.1%} | {rep['blank_recall']:.1%} "
                        f"| {' / '.join(f'{v / 2:.1%}' for v in pairs.values())} | {top} |")

    lines = ["Tập: " + ", ".join(f"`{p.config.version}`" for p in predictors) + f". {args.n_per_class} cửa sổ/gloss mỗi mức.",
             "Mức 1× = tăng cường lúc huấn luyện (xoay 12°, co giãn 12%, dịch 0.1 vai, cỡ tay 12%, nhiễu 0.01, mất tay ≤ 8 frame).", "",
             "| kiến trúc | mức nhiễu | acc | macro-F1 | acc số đếm | acc từ thường | blank đúng | nhầm bố↔hiểu / em trai↔hiểu (TB 2 chiều) | nhầm nhiều nhất |",
             "|---|---|---|---|---|---|---|---|---|", *rows]
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "stress.md").write_text(text + "\n", encoding="utf-8")
    write_json(REPORT_DIR / "stress.json", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
