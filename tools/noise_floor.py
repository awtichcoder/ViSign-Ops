"""GĐ4: mức nền nhiễu của MediaPipe và đối chiếu với nhiễu giả lập trong augmentation / bài chịu nhiễu.

    python -m tools.noise_floor                 # 10 video QIPEDC
    python -m tools.noise_floor --limit 3

1. Mức nền: cùng frame gốc (1280×720 không nén) so với CHÍNH NÓ sau hai thay đổi không nhìn thấy được:
   - JPEG chất lượng 95 (cùng độ phân giải);
   - dịch ảnh 1 pixel theo chiều ngang (mép lặp lại).
   Mức nền = p95 sai số tay lớn nhất của hai phép thử (cách gộp giống bài so khớp: p95 từng video, lấy video
   lớn nhất, tay trái/phải lớn hơn). Tiêu chí keypoint mới: p95 của cấu hình ≤ FLOOR_FACTOR × mức nền.
2. Cấu trúc sai số tay (trong không gian đặc trưng, đơn vị = bề rộng vai): phần lệch CẢ BÀN TAY (trung bình 21 điểm)
   và phần lệch TỪNG ĐIỂM, độ lệch chuẩn theo x, y, z, tỷ lệ frame "nhảy" (sai số TB > 0.1 vai).
3. Nhiễu giả lập: augmentation ở mức 1× và 2.5× (training.stress.scaled) dời mỗi điểm tay bao nhiêu bề rộng vai,
   tách phần biến đổi chung của cả cửa sổ (xoay/co giãn/dịch/cỡ tay) và phần nhiễu RIÊNG TỪNG FRAME.

Kết quả: docs/gd4/noise_floor.md và .json. Chỉ ghi số thống kê, không ghi keypoint.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from typing import Any

import numpy as np

from backend.keypoints import layout as L
from backend.keypoints.normalize import normalize_raw_sequence
from backend.live.frames import FrameConfig
from tools.frame_variants import REFERENCE, load_videos, run_config, run_reference
from tools.mediapipe_parity import REPORT_DIR, aggregate, compare_keypoints

PROBES: dict[str, tuple[FrameConfig, int, str]] = {
    "jpeg95": (FrameConfig(1280, 720, 95), 0, "JPEG chất lượng 95, cùng độ phân giải"),
    "shift1px": (REFERENCE, 1, "dịch ảnh 1 pixel theo chiều ngang"),
}
FLOOR_FACTOR = 1.2
HANDS = ("left_hand", "right_hand")
HAND_FEAT = {"left_hand": L.FEAT_LEFT, "right_hand": L.FEAT_RIGHT}
JUMP = 0.1          # frame có sai số TB của bàn tay > 0.1 bề rộng vai = "nhảy"


def hand_p95(agg: dict[str, Any]) -> float:
    return max(agg["blocks"][h].get("p95", 0.0) for h in HANDS)


def hand_errors(ref: np.ndarray, other: np.ndarray, aspect: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Mỗi tay: (chỉ số frame, sai số điểm tay (n, 21, 3)) trong không gian đặc trưng, chỉ frame cả hai bản đều
    thấy tay."""
    fr, vr = normalize_raw_sequence(ref, aspect)
    fo, vo = normalize_raw_sequence(other, aspect)
    out = []
    for h in HANDS:
        a = fr[:, HAND_FEAT[h]].reshape(len(fr), L.HAND_N, 3)
        b = fo[:, HAND_FEAT[h]].reshape(len(fo), L.HAND_N, 3)
        ok = vr & vo & np.any(a != 0, axis=(1, 2)) & np.any(b != 0, axis=(1, 2))
        out.append((np.flatnonzero(ok), b[ok] - a[ok]))
    return out


def temporal_structure(segments: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    """Cú "nhảy" kéo dài bao nhiêu frame liền nhau; lệch cả bàn tay ở frame thường có tương quan theo thời gian không."""
    runs, lag_pairs = [], []
    for idx, d in segments:
        if not len(d):
            continue
        rigid = d.mean(axis=1)
        jump = np.linalg.norm(d, axis=2).mean(axis=1) > JUMP
        run = 0
        for i in range(len(idx)):
            if jump[i] and (run == 0 or idx[i] == idx[i - 1] + 1):
                run += 1
            else:
                if run:
                    runs.append(run)
                run = 1 if jump[i] else 0
        if run:
            runs.append(run)
        nxt = (np.diff(idx) == 1) & ~jump[:-1] & ~jump[1:]
        lag_pairs.append(np.stack([rigid[:-1][nxt], rigid[1:][nxt]], axis=1))
    pairs = np.concatenate(lag_pairs) if lag_pairs else np.zeros((0, 2, 3))
    lag1 = [float(np.corrcoef(pairs[:, 0, k], pairs[:, 1, k])[0, 1]) if len(pairs) > 2 else None for k in range(3)]
    return {"jump_runs": len(runs), "jump_run_mean": float(np.mean(runs)) if runs else None,
            "jump_run_max": int(max(runs)) if runs else None, "calm_rigid_lag1_xyz": lag1}


def error_structure(d: np.ndarray) -> dict[str, Any]:
    """d (n, 21, 3) -> thống kê cấu trúc sai số."""
    if not len(d):
        return {"n_hand_frames": 0}
    e3 = np.linalg.norm(d, axis=2)
    rigid = d.mean(axis=1)                              # lệch cả bàn tay
    resid = d - rigid[:, None]                          # lệch từng điểm quanh tâm bàn tay
    per_frame = e3.mean(axis=1)
    jump = per_frame > JUMP
    q = lambda x, p: float(np.percentile(x, p))  # noqa: E731
    return {
        "n_hand_frames": int(len(d)),
        "point_err_p50": q(e3, 50), "point_err_p95": q(e3, 95), "point_err_p99": q(e3, 99),
        "point_err_xy_p95": q(np.linalg.norm(d[..., :2], axis=2), 95),
        "rigid_share": float((rigid ** 2).sum() * L.HAND_N / max((d ** 2).sum(), 1e-12)),
        "rigid_std_xyz": rigid.std(axis=0).tolist(), "resid_std_xyz": resid.reshape(-1, 3).std(axis=0).tolist(),
        "jump_frames": float(jump.mean()),
        # khi không "nhảy": phần dao động nhỏ thường gặp
        "calm_rigid_std_xyz": rigid[~jump].std(axis=0).tolist() if (~jump).any() else None,
        "calm_resid_std_xyz": resid[~jump].reshape(-1, 3).std(axis=0).tolist() if (~jump).any() else None,
        # khi "nhảy": độ lớn lệch cả bàn tay
        "jump_rigid_norm_p50": q(np.linalg.norm(rigid[jump], axis=1), 50) if jump.any() else None,
        "jump_rigid_norm_p95": q(np.linalg.norm(rigid[jump], axis=1), 95) if jump.any() else None,
        "jump_resid_std_xyz": resid[jump].reshape(-1, 3).std(axis=0).tolist() if jump.any() else None,
        "jump_rigid_rms_xyz": np.sqrt((rigid[jump] ** 2).mean(axis=0)).tolist() if jump.any() else None,
    }


def measure_floor(videos: list[Any]) -> dict[str, Any]:
    """Cần v.py_raw (cấu hình gốc) cho mỗi video."""
    out: dict[str, Any] = {"probes": {}}
    for name, (cfg, shift, desc) in PROBES.items():
        per_video, segs = {}, []
        for v in videos:
            raw, *_ = run_config(v, cfg, shift_px=shift)
            per_video[v.id] = compare_keypoints(v.py_raw, raw, v.aspect)
            segs += hand_errors(v.py_raw, raw, v.aspect)
        agg = aggregate(per_video, videos)
        out["probes"][name] = {"description": desc, "hand_p95": hand_p95(agg),
                               "hand_mean": max(agg["blocks"][h].get("mean", 0.0) for h in HANDS),
                               "occlusion_mismatch": agg["occlusion_mismatch"],
                               "occlusion_detail": agg["occlusion_detail"],
                               "structure": error_structure(np.concatenate([d for _, d in segs]))
                               | temporal_structure(segs)}
        print(f"  mức nền {name}: p95 tay {out['probes'][name]['hand_p95']:.4f}")
    out["floor"] = max(p["hand_p95"] for p in out["probes"].values())
    out["factor"] = FLOOR_FACTOR
    out["threshold"] = FLOOR_FACTOR * out["floor"]
    return out


def augmentation_displacement(n_windows: int = 400, seed: int = 5) -> dict[str, Any]:
    """Nhiễu giả lập dời điểm tay bao nhiêu (bề rộng vai), gộp mọi điểm tay có mặt: p50 / p95 / p99.

    toàn phần = xoay/co giãn/dịch/cỡ tay + nhiễu riêng từng frame; riêng từng frame = chỉ phần đổi theo frame
    (nhiễu Gauss, và nhiễu MediaPipe thật nếu có), là phần so được với mức nền."""
    from training.data import WindowConfig, augment_features, load_clips, make_window, positive_span
    from training.stress import scaled, stress_levels
    from training.train import choose_split

    rng = np.random.default_rng(seed)
    _, _, val_clips, _ = choose_split(load_clips(), None)
    base = [make_window(c, positive_span(c, rng, WindowConfig()), None, None)
            for c in (val_clips[int(rng.integers(len(val_clips)))] for _ in range(n_windows))]
    hand_pts = np.r_[L.FEAT_LEFT, L.FEAT_RIGHT].reshape(-1, 3)[:, 0] // 3   # chỉ số điểm tay

    out: dict[str, Any] = {}
    for k, mp in stress_levels():
        full = replace(scaled(k, mp=mp), hand_drop_p=0.0, fps_p=0.0)
        frame_only = replace(full, rot_deg=0.0, scale=0.0, shift=0.0, hand_scale=0.0)
        row = {}
        for name, cfg in (("toàn phần", full), ("riêng từng frame", frame_only)):
            d = []
            for f in base:
                a = augment_features(f, rng, cfg).reshape(len(f), -1, 3)
                b = f.reshape(len(f), -1, 3)
                both = np.any(b[:, hand_pts] != 0, axis=2) & np.any(a[:, hand_pts] != 0, axis=2)
                d.append(np.linalg.norm(a[:, hand_pts] - b[:, hand_pts], axis=2)[both])
            e = np.concatenate(d)
            row[name] = {q: float(np.percentile(e, int(q[1:]))) for q in ("p50", "p95", "p99")}
        out[f"{k:g}×" + (f" + nhiễu thật {mp:g}×" if mp else "")] = row
    return out


def write_md(res: dict[str, Any], n_videos: int, n_frames: int) -> None:
    f = res["floor"]
    md = ["# GĐ4: mức nền nhiễu của MediaPipe", "",
          f"Sinh tự động bởi `python -m tools.noise_floor`. {n_videos} video QIPEDC, {n_frames} frame. Cùng frame gốc "
          "1280×720 không nén so với chính nó sau một thay đổi không nhìn thấy được. Sai số trong không gian đặc trưng "
          "(đã chuẩn hóa theo vai), đơn vị = **bề rộng vai**, khoảng cách 3D mỗi điểm. p95 tay: p95 từng video, lấy "
          "video lớn nhất, tay lớn hơn (giống bài so khớp).", "",
          "| phép thử | p95 tay | TB tay | p50 / p95 / p99 điểm tay (gộp) | p95 x,y | tỷ lệ lệch cả bàn tay | "
          "frame \"nhảy\" (TB > 0.1) | tay khuất lệch |", "|---|---|---|---|---|---|---|---|"]
    for name, p in res["probes"].items():
        s = p["structure"]
        md.append(f"| {p['description']} | {p['hand_p95']:.4f} | {p['hand_mean']:.4f} | "
                  f"{s['point_err_p50']:.4f} / {s['point_err_p95']:.4f} / {s['point_err_p99']:.4f} | "
                  f"{s['point_err_xy_p95']:.4f} | {s['rigid_share']:.0%} | {s['jump_frames']:.1%} | "
                  f"{p['occlusion_mismatch']:.1%} |")
    md += ["", f"**Mức nền = {f:.4f}** (lớn hơn trong hai phép thử). Tiêu chí keypoint mới: p95 tay ≤ "
           f"{res['factor']:g} × mức nền = **{res['threshold']:.4f}**.", "",
           "## Cấu trúc sai số (độ lệch chuẩn x / y / z, bề rộng vai)", "",
           "| phép thử | lệch cả bàn tay, frame thường | lệch từng điểm, frame thường | frame nhảy: lệch cả bàn tay p50 / p95 "
           "| frame nhảy: lệch từng điểm |", "|---|---|---|---|---|"]

    def xyz(v: list[float] | None) -> str:
        return "–" if v is None else " / ".join(f"{x:.4f}" for x in v)

    for name, p in res["probes"].items():
        s = p["structure"]
        jp = "–" if s["jump_rigid_norm_p50"] is None else f"{s['jump_rigid_norm_p50']:.3f} / {s['jump_rigid_norm_p95']:.3f}"
        md.append(f"| {name} | {xyz(s['calm_rigid_std_xyz'])} | {xyz(s['calm_resid_std_xyz'])} | {jp} | "
                  f"{xyz(s['jump_resid_std_xyz'])} |")
    if res.get("augmentation"):
        real = res["probes"]["jpeg95"]["structure"]
        md += ["", "## Nhiễu giả lập trong augmentation / bài chịu nhiễu so với nhiễu thật", "",
               "Độ dời mỗi điểm tay (3D, bề rộng vai) so với cửa sổ chưa tăng cường, gộp mọi điểm tay của 400 cửa sổ "
               "dương tập val (frame mất tay không tính). *Toàn phần* gồm xoay/co giãn/dịch/cỡ tay (giống nhau cho cả "
               "cửa sổ, mô phỏng khác người ký). *Riêng từng frame* chỉ gồm phần đổi theo từng frame, tức phần so được "
               "với dao động của MediaPipe. Hàng đầu là nhiễu thật (JPEG 95, gộp cùng cách).", "",
               "| mức | toàn phần p50 / p95 / p99 | riêng từng frame p50 / p95 / p99 |", "|---|---|---|",
               f"| **MediaPipe thật (JPEG 95)** | | **{real['point_err_p50']:.3f} / {real['point_err_p95']:.3f} / "
               f"{real['point_err_p99']:.3f}** |"]
        for k, row in res["augmentation"].items():
            a, b = row["toàn phần"], row["riêng từng frame"]
            md.append(f"| {k} | {a['p50']:.3f} / {a['p95']:.3f} / {a['p99']:.3f} | "
                      f"{b['p50']:.3f} / {b['p95']:.3f} / {b['p99']:.3f} |")
    (REPORT_DIR / "noise_floor.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-augmentation", action="store_true")
    ap.add_argument("--augmentation-only", action="store_true", help="dùng mức nền trong noise_floor.json")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    videos = load_videos(args.limit)
    if args.augmentation_only:          # giữ mức nền đã đo, chỉ tính lại phần augmentation (sau khi đổi MP_NOISE)
        res = json.loads((REPORT_DIR / "noise_floor.json").read_text(encoding="utf-8"))
        for v in videos:
            v.ts = v.ts[: res.get("frames_per_video", {}).get(v.id, len(v.ts))]
    else:
        for v in videos:
            run_reference(v)
        res = measure_floor(videos)
        res["frames_per_video"] = {v.id: len(v.ts) for v in videos}
    if not args.skip_augmentation:
        res["augmentation"] = augmentation_displacement()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "noise_floor.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(res, len(videos), sum(len(v.ts) for v in videos))
    print((REPORT_DIR / "noise_floor.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
