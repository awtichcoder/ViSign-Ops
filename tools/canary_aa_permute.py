"""GĐ6: đo tỷ lệ rollback nhầm của ngưỡng độ trễ bằng hoán vị, từ số liệu đã ghi (logs/canary_raw/*.json).

    python -m tools.canary_drills --record-aa 900 --rounds 2     # ghi lưu lượng A/A dài, tắt rollback tự động
    python -m tools.canary_aa_permute                            # -> docs/gd6/aa_permute.md
    python -m tools.canary_aa_permute --gloss                    # ngưỡng số gloss mỗi frame -> docs/gd6/aa_permute_gloss.md

Trong A/A hai bên giống hệt nhau, nên phiên nào là "canary" chỉ là nhãn ngẫu nhiên. Gán lại nhãn ngẫu nhiên (10%) rất
nhiều lần trên cùng lưu lượng thật rồi chạy lại quy tắc rollback theo thời gian sẽ cho tỷ lệ rollback nhầm chính xác
hơn nhiều so với vài vòng A/A. Nhân độ trễ của nhóm "canary" với k > 1 thì đo được tỷ lệ bắt đúng.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from backend.config import ROOT, get_settings
from backend.release import load_release_config
from backend.release.judge import HIST_BIN_MS, HIST_BINS, hist_p95, p95_excess_boot

RAW_DIR = ROOT / "logs" / "canary_raw"
STEP_S = 5.0            # máy chủ kiểm tra mỗi giây; ở đây mỗi 5 s cho nhanh
HORIZON_S = 360.0       # như thời lượng một vòng A/A


def load(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """-> (thời điểm frame, ms, chỉ số phiên), gộp hai bên (A/A: giống nhau)."""
    raw = json.loads(path.read_text("utf-8"))
    rows = [tuple(r) for side in ("stable", "canary") for r in raw[side]["frames"]]
    ids = {s: i for i, s in enumerate(dict.fromkeys(r[2] for r in rows))}
    return (np.array([r[0] for r in rows]), np.array([r[1] for r in rows]), np.array([ids[r[2]] for r in rows]))


def cumulative(t: np.ndarray, ms: np.ndarray, sid: np.ndarray, t0: float, scale: float) -> np.ndarray:
    """Histogram cộng dồn [bước thời gian x phiên x ô] trong [t0, t0 + HORIZON_S]."""
    keep = (t >= t0) & (t < t0 + HORIZON_S)
    t, ms, sid = t[keep] - t0, ms[keep] * scale, sid[keep]
    _, sid = np.unique(sid, return_inverse=True)
    steps, n = int(HORIZON_S / STEP_S), int(sid.max()) + 1
    col = np.clip(ms / HIST_BIN_MS, 0, HIST_BINS - 1).astype(np.int64)
    flat = ((t // STEP_S).astype(np.int64) * n + sid) * HIST_BINS + col
    h = np.bincount(flat, minlength=steps * n * HIST_BINS).astype(np.float32)
    return np.cumsum(h.reshape(steps, n, HIST_BINS), axis=0)


def simulate(segments: list[tuple[Any, Any, Any, float]], scale: float, perms: int, percent: float, cfg: Any,
             confidences: list[float], min_sessions: list[int], seed: int = 1) -> dict[tuple[float, int], float]:
    """Tỷ lệ rollback theo (mức tin cậy; 0 = quy tắc gốc không có sai số đo, số phiên tối thiểu)."""
    rng = np.random.default_rng(seed)
    hit = {(c, m): 0 for c in confidences for m in min_sessions}
    total = 0
    for t, ms, sid, t0 in segments:
        base = cumulative(t, ms, sid, t0, 1.0)
        total_h = base.sum(1)
        slow = base if scale == 1.0 else cumulative(t, ms, sid, t0, scale)
        for _ in range(perms):
            total += 1
            can = rng.random(base.shape[1]) < percent / 100
            if can.sum() < min(min_sessions) or (~can).sum() < min(min_sessions):
                continue
            hc, hs = slow[:, can].sum(1), total_h - base[:, can].sum(1)
            nc = (slow[:, can].sum(2) > 0).sum(1)
            ok = (hc.sum(1) >= cfg.min_frames) & (hs.sum(1) >= cfg.min_frames)
            pc, ps = hist_p95(hc), hist_p95(hs)
            over = ok & (pc > np.maximum(ps * cfg.latency_p95_ratio, ps + cfg.latency_min_abs_ms))
            for m in min_sessions:
                times = np.flatnonzero(over & (nc >= m))
                pending = set(confidences)
                if 0.0 in pending and len(times):
                    hit[(0.0, m)] += 1
                pending.discard(0.0)
                for k in times:
                    if not pending:
                        break
                    c_h, s_h = slow[k][can], base[k][~can]
                    c_h, s_h = c_h[c_h.sum(1) > 0], s_h[s_h.sum(1) > 0]
                    ex = p95_excess_boot(s_h, c_h, cfg.latency_p95_ratio, cfg.latency_min_abs_ms, n_boot=200)
                    for conf in sorted(pending):
                        if np.quantile(ex, 1 - conf) > 0:
                            hit[(conf, m)] += 1
                            pending.discard(conf)
    return {k: v / total for k, v in hit.items()}


def simulate_gloss(files: list[Path], thin: float, perms: int, percent: float, cfg: Any, ratios: list[float],
                   seed: int = 1) -> dict[float, float]:
    """Tỷ lệ rollback của ngưỡng số gloss mỗi frame. Gloss của nhóm "canary" bị bỏ ngẫu nhiên, giữ lại tỷ lệ `thin`
    (1 = A/A)."""
    rng = np.random.default_rng(seed)
    hit, total, steps = {r: 0 for r in ratios}, 0, int(HORIZON_S / STEP_S)
    for f in files:
        raw = json.loads(f.read_text("utf-8"))
        rows = [(t, sid, k) for side in ("stable", "canary") for k, name in enumerate(("frames", "glosses"))
                for t, sid in ((r[0], r[-1]) for r in raw[side][name])]
        ids = {s: i for i, s in enumerate(dict.fromkeys(r[1] for r in rows))}
        t, sid, kind = (np.array([r[0] for r in rows]), np.array([ids[r[1]] for r in rows]), np.array([r[2] for r in rows]))
        for t0 in np.arange(0, t.max() - HORIZON_S + 30, HORIZON_S / 2):
            keep = (t >= t0) & (t < t0 + HORIZON_S)
            _, s = np.unique(sid[keep], return_inverse=True)
            n, step = int(s.max()) + 1, ((t[keep] - t0) // STEP_S).astype(int)
            cnt = np.bincount((kind[keep] * steps + step) * n + s, minlength=2 * steps * n).reshape(2, steps, n)
            for _ in range(perms):
                total += 1
                can = rng.random(n) < percent / 100
                fr, gl = np.cumsum(cnt[0], axis=0), cnt[1]
                gc = np.cumsum(rng.binomial(gl[:, can], thin).sum(1))
                gs, fc, fs = np.cumsum(gl[:, ~can].sum(1)), fr[:, can].sum(1), fr[:, ~can].sum(1)
                ok = ((fc >= cfg.min_frames_gloss) & (fs >= cfg.min_frames_gloss)
                      & ((fr[:, can] > 0).sum(1) >= cfg.min_sessions) & ((fr[:, ~can] > 0).sum(1) >= cfg.min_sessions))
                for r in ratios:
                    hit[r] += bool(np.any(ok & (gc * np.maximum(fs, 1) < r * gs * np.maximum(fc, 1))))
    return {r: h / total for r, h in hit.items()}


def gloss_report(files: list[Path], perms: int, release: Any) -> str:
    ratios, thins = [0.3, 0.5, 0.7], [1.0, 0.7, 0.5, 0.3, 0.1]
    files = [f for f in files if "glosses" in json.loads(f.read_text("utf-8"))["stable"]]
    if not files:
        raise SystemExit("chưa có bản ghi A/A có số gloss: chạy `python -m tools.canary_drills --record-aa 900` trước")
    res = {t: simulate_gloss(files, t, perms, release.router.canary_percent, release.rollback, ratios) for t in thins}
    md = ["# GĐ6: ngưỡng số gloss mỗi frame, rollback nhầm và bắt đúng (hoán vị nhãn trên lưu lượng A/A)", "",
          f"Sinh bởi `python -m tools.canary_aa_permute --gloss`. {len(files)} bản ghi A/A, đoạn {HORIZON_S:g} s chồng nhau một nửa, "
          f"{perms} lần gán nhãn canary ngẫu nhiên {release.router.canary_percent:g}% mỗi đoạn, kiểm tra mỗi {STEP_S:g} s, tối "
          f"thiểu {release.rollback.min_sessions} phiên và {release.rollback.min_frames_gloss} frame mỗi bên.", "",
          "Ô = tỷ lệ lần chạy bị rollback. Cột 100% là A/A (**rollback nhầm**). Các cột khác: canary chỉ ra được từng ấy phần "
          "trăm số gloss (bỏ ngẫu nhiên phần còn lại). Một số lần gán không đủ 3 phiên canary trong đoạn nên không thể "
          "rollback.", "",
          "| ngưỡng (so với stable) | " + " | ".join(f"canary ra {t:.0%} gloss" for t in thins) + " |", "|---|" + "---|" * len(thins)]
    for r in ratios:
        md.append(f"| < {r:g} lần{' (đang dùng)' if r == release.rollback.gloss_rate_ratio else ''} | "
                  + " | ".join(f"{res[t][r]:.1%}" for t in thins) + " |")
    return "\n".join(md) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--perms", type=int, default=300, help="số lần gán nhãn mỗi đoạn 480 s")
    ap.add_argument("--glob", default="aa_*.json")
    ap.add_argument("--no-docs", action="store_true")
    ap.add_argument("--gloss", action="store_true", help="đo ngưỡng số gloss mỗi frame thay cho độ trễ")
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR, help="thư mục số liệu (thí nghiệm C: logs/exp_c_raw/<lần chạy>)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    release = load_release_config(get_settings().release_config_path)
    cfg = release.rollback
    files = sorted(args.raw_dir.glob(args.glob))
    if args.gloss:
        text = gloss_report(files, args.perms, release)
        print(text)
        if not args.no_docs:
            (ROOT / "docs" / "gd6" / "aa_permute_gloss.md").write_text(text, encoding="utf-8")
        return 0
    segments = []
    for f in files:
        t, ms, sid = load(f)
        segments += [(t, ms, sid, t0) for t0 in np.arange(0, t.max() - HORIZON_S + 30, HORIZON_S / 2)]
        if t.max() < HORIZON_S - 30:
            print(f"bỏ qua {f.name}: chỉ {t.max():.0f} s")
    if not segments:
        raise SystemExit("chưa có số liệu: chạy `python -m tools.canary_drills --record-aa 900 --rounds 2` trước")
    confs, mins = [0.0, 0.90, 0.95, 0.99], [3, 5]
    scales = [1.0, 1.3, 1.5, 2.0, 3.0]
    md = ["# GĐ6: tỷ lệ rollback nhầm của ngưỡng độ trễ frame (hoán vị nhãn trên lưu lượng A/A)", "",
          f"Sinh bởi `python -m tools.canary_aa_permute`. {len(files)} bản ghi A/A, {len(segments)} đoạn "
          f"{HORIZON_S:g} s (chồng nhau một nửa), {args.perms} lần gán nhãn canary ngẫu nhiên "
          f"{release.router.canary_percent:g}% mỗi đoạn, kiểm tra mỗi {STEP_S:g} s.", "",
          "Ô = tỷ lệ lần chạy bị rollback. Cột ×1 là A/A (**rollback nhầm**, cần thấp); cột ×k là độ trễ canary nhân k "
          "(**bắt đúng**, cần cao khi k lớn hơn hẳn 1,3).", "",
          "| quy tắc | phiên tối thiểu | " + " | ".join(f"×{s:g}" for s in scales) + " |",
          "|---|---|" + "---|" * len(scales)]
    res = {s: simulate(segments, s, args.perms, release.router.canary_percent, cfg, confs, mins) for s in scales}
    for c in confs:
        for m in mins:
            name = "gốc (chỉ so hai p95)" if c == 0 else f"vượt hơn sai số đo, tin cậy {c:.0%}"
            md.append(f"| {name} | {m} | " + " | ".join(f"{res[s][(c, m)]:.1%}" for s in scales) + " |")
    text = "\n".join(md) + "\n"
    print(text)
    if not args.no_docs:
        (ROOT / "docs" / "gd6" / "aa_permute.md").write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
