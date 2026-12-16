"""Thống kê cho cổng phát hành: kiểm định KHÔNG THUA KÉM trên dữ liệu ghép cặp.

Hai phiên bản luôn được chấm trên CÙNG câu, CÙNG cửa sổ, CÙNG lượt ký, nên dùng hiệu ghép cặp: chỉ những đơn vị mà hai
bên cho kết quả khác nhau mới góp vào sai số.

Hai cách tính cận một phía, cổng lấy cận BẤT LỢI hơn cho canary:
- `tango_lower`: khoảng tin cậy điểm (score) của Tango (1998) cho hiệu hai tỷ lệ ghép cặp. Vẫn đúng khi số cặp khác nhau
  rất ít hoặc bằng 0 (bootstrap khi đó cho sai số 0, quá lạc quan). Coi các đơn vị độc lập.
- `cluster_bounds`: bootstrap chọn lại CỤM (video). Nhiều cửa sổ cắt từ một video không độc lập với nhau.
"""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def z_one_sided(confidence: float) -> float:
    return NormalDist().inv_cdf(confidence)


def _tango_z(b: int, c: int, n: int, d: float) -> float:
    """Thống kê điểm khi hiệu thật = d. b: số cặp chỉ canary đạt, c: chỉ stable đạt."""
    qa, qb, qc = 2 * n, -b - c + (2 * n - b + c) * d, -c * d * (1 - d)
    q = (math.sqrt(max(0.0, qb * qb - 4 * qa * qc)) - qb) / (2 * qa)
    var = n * (2 * q + d * (1 - d))
    num = b - c - n * d
    return num / math.sqrt(var) if var > 1e-15 else math.copysign(math.inf, num) if num else 0.0


def tango_lower(b: int, c: int, n: int, confidence: float = 0.95) -> float:
    """Cận dưới một phía của (tỷ lệ canary − tỷ lệ stable)."""
    if n <= 0:
        raise ValueError("n phải > 0")
    z, lo, hi = z_one_sided(confidence), -1.0, (b - c) / n
    for _ in range(60):
        mid = (lo + hi) / 2
        if _tango_z(b, c, n, mid) > z:
            lo = mid
        else:
            hi = mid
    return hi


def tango_upper(b: int, c: int, n: int, confidence: float = 0.95) -> float:
    return -tango_lower(c, b, n, confidence)


def paired_counts(stable: np.ndarray, canary: np.ndarray) -> tuple[int, int, int]:
    """-> (chỉ canary đạt, chỉ stable đạt, số cặp)."""
    s, c = np.asarray(stable, dtype=bool), np.asarray(canary, dtype=bool)
    if s.shape != c.shape:
        raise ValueError("hai bên phải được chấm trên cùng các đơn vị")
    return int(np.sum(c & ~s)), int(np.sum(s & ~c)), len(s)


def cluster_weights(k: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """(reps, k): mỗi hàng là số lần từng cụm được chọn lại."""
    return rng.multinomial(k, np.full(k, 1 / k), size=reps).astype(np.float64)


def cluster_bounds(diffs: np.ndarray, confidence: float) -> tuple[float, float]:
    """(cận dưới, cận trên), mỗi cận là MỘT phía ở mức `confidence`, từ các hiệu bootstrap."""
    return float(np.quantile(diffs, 1 - confidence)), float(np.quantile(diffs, confidence))


def per_cluster_sum(values: np.ndarray, cluster: np.ndarray, k: int) -> np.ndarray:
    return np.bincount(cluster, weights=np.asarray(values, dtype=np.float64), minlength=k)


def macro_f1_by_weight(y: np.ndarray, pred: np.ndarray, cluster: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Macro-F1 trên các lớp có mặt, cho từng hàng trọng số cụm w (reps, k). Khớp training.evaluate khi w toàn 1."""
    k, classes = w.shape[1], np.unique(y)
    total, present = np.zeros(len(w)), np.zeros(len(w))
    for c in classes:
        t, p = y == c, pred == c
        tp, fp, fn = (w @ per_cluster_sum(v, cluster, k) for v in (t & p, ~t & p, t & ~p))
        has = tp + fn > 0
        total += np.where(has, 2 * tp / np.maximum(2 * tp + fp + fn, 1e-12), 0.0)
        present += has
    return total / np.maximum(present, 1)
