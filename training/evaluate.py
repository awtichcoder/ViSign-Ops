"""Chỉ số đánh giá: chung, theo nhóm (số đếm / từ thường), theo cặp dễ nhầm, ma trận nhầm lẫn.

Accuracy/F1 tính trên cửa sổ DƯƠNG (có gloss thật). Cửa sổ blank đánh giá riêng:
`blank_recall` là tỷ lệ cửa sổ không-ký được nhận đúng là blank, tức không phát gloss sai.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from backend.vocab import load_vocab
from training.data import NUMBER_CATEGORY

WATCH_PAIRS = (("bố", "hiểu"), ("em trai", "hiểu"))   # cặp từ thường DTW thấp (data_sources.md §2.2)


def _prf(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> dict[int, tuple[float, float, float, int]]:
    out = {}
    for c in classes:
        tp = int(np.sum((y_pred == c) & (y_true == c)))
        fp = int(np.sum((y_pred == c) & (y_true != c)))
        fn = int(np.sum((y_pred != c) & (y_true == c)))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out[c] = (p, r, f, tp + fn)
    return out


GROUPS = ("chung", "VSL", "số đếm", "từ thường", "asl_extra")


def group_ids(labels: list[str] | None = None) -> dict[str, list[int]]:
    """Chỉ số lớp (theo `labels` của gói, không gồm blank) của từng nhóm.

    "VSL", "số đếm" và "từ thường" chỉ gồm gloss VSL; "asl_extra" (ILY) tách riêng để không lẫn vào kết quả 30 từ VSL.
    "chung" = mọi lớp. Mặc định `labels` = từ điển hiện hành."""
    vocab = load_vocab()
    labels = vocab.labels if labels is None else labels
    entries = [vocab.find(g) for g in labels]
    nums = [i for i, e in enumerate(entries) if e.group == "vsl" and e.category == NUMBER_CATEGORY]
    return {"chung": list(range(len(labels))), "VSL": [i for i, e in enumerate(entries) if e.group == "vsl"],
            "số đếm": nums,
            "từ thường": [i for i, e in enumerate(entries) if e.group == "vsl" and i not in nums],
            "asl_extra": [i for i, e in enumerate(entries) if e.group == "asl_extra"]}


def evaluate(y_true: np.ndarray, y_pred: np.ndarray, blank_index: int,
             labels: list[str] | None = None) -> dict[str, Any]:
    """`labels` = các lớp của GÓI (không gồm blank), mặc định từ điển hiện hành. Gói cũ (30 lớp, blank = 30)
    phải truyền labels của gói, nếu không lớp 30 (blank của gói) bị đọc thành gloss thứ 31 của từ điển."""
    vocab = load_vocab()
    labels = vocab.labels if labels is None else list(labels)
    if blank_index != len(labels):
        raise ValueError(f"blank_index {blank_index} phải bằng số lớp {len(labels)} (blank là lớp cuối)")
    groups = group_ids(labels)
    pos = y_true != blank_index
    yt, yp = y_true[pos], y_pred[pos]
    report: dict[str, Any] = {"n_windows": int(pos.sum()), "n_blank_windows": int((~pos).sum())}

    report["blank_recall"] = float(np.mean(y_pred[~pos] == blank_index)) if (~pos).any() else None
    report["positive_as_blank"] = float(np.mean(yp == blank_index)) if len(yp) else None

    for name, ids in groups.items():
        m = np.isin(yt, ids)
        present = [c for c in ids if np.any(yt == c)]
        prf = _prf(yt[m], yp[m], present)
        report[name] = {
            "n": int(m.sum()),
            "accuracy": float(np.mean(yt[m] == yp[m])) if m.any() else None,
            "macro_f1": float(np.mean([v[2] for v in prf.values()])) if prf else None,
        }
    per_class = _prf(yt, yp, list(range(len(labels))))
    report["per_class"] = {labels[c]: {"precision": v[0], "recall": v[1], "f1": v[2], "support": v[3]}
                           for c, v in per_class.items() if v[3]}

    pairs = {}
    for a, b in WATCH_PAIRS:
        ia, ib = labels.index(vocab.find(a).gloss), labels.index(vocab.find(b).gloss)
        for x, y, ix, iy in ((a, b, ia, ib), (b, a, ib, ia)):
            n = int(np.sum(yt == ix))
            pairs[f"{x} → {y}"] = {"rate": float(np.sum((yt == ix) & (yp == iy)) / n) if n else None, "n": n}
    report["watch_pairs"] = pairs

    cm = np.zeros((len(labels) + 1, len(labels) + 1), dtype=np.int64)   # +1: dự đoán blank
    for t, p in zip(yt, yp):
        cm[t, p] += 1
    report["confusion"] = cm.tolist()
    nums = groups["số đếm"]
    off = [(int(cm[i, j]), labels[i], labels[j] if j < len(labels) else "_blank")
           for i in range(len(labels)) for j in range(len(labels) + 1) if i != j and cm[i, j] > 0]
    report["labels"] = labels
    report["top_confusions"] = [{"true": t, "pred": p, "count": n, "in_numbers": t in [labels[k] for k in nums]}
                                for n, t, p in sorted(off, reverse=True)[:15]]
    return report


def plot_confusion(report: dict[str, Any], path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(report.get("labels") or load_vocab().labels) + ["_blank"]
    cm = np.asarray(report["confusion"], dtype=np.float64)[: len(labels) - 1]
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm), where=rows > 0)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=8)
    ax.set_yticks(range(len(labels) - 1), labels[:-1], fontsize=8)
    ax.set_xlabel("dự đoán")
    ax.set_ylabel("thật")
    ax.set_title(title, fontsize=10)
    g = group_ids(labels[:-1])
    # vạch ngăn: từ thường | số đếm | asl_extra (từ điển xếp theo thứ tự này)
    cuts = [min(g["số đếm"])] if g["số đếm"] else []
    cuts += [min(g["asl_extra"])] if g["asl_extra"] else []
    for c in cuts:
        v = c - 0.5
        ax.axhline(v, color="#c33", lw=0.8)
        ax.axvline(v, color="#c33", lw=0.8)
    fig.colorbar(im, ax=ax, fraction=0.03, label="tỷ lệ theo hàng")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summary_rows(report: dict[str, Any]) -> list[str]:
    def f(x: float | None) -> str:
        return "-" if x is None else f"{x:.1%}"
    rows = [f"| {g} | {report[g]['n']} | {f(report[g]['accuracy'])} | {f(report[g]['macro_f1'])} |"
            for g in GROUPS if g in report and report[g]["n"]]
    return ["| nhóm | số cửa sổ | accuracy | macro-F1 |", "|---|---|---|---|", *rows]
