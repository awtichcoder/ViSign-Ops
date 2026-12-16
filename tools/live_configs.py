"""GĐ4: chọn cấu hình frame cho pipeline live (độ phân giải đầu vào × chất lượng JPEG).

    python -m tools.live_configs                       # 10 video, mọi cấu hình
    python -m tools.live_configs --limit 3 --configs 640x360_q80

Mỗi cấu hình: frame gốc -> `backend.live.frames.prepare` (thu nhỏ + JPEG) -> MediaPipe Python, so với cấu hình GỐC
(1280×720 không nén, đúng như lúc trích dữ liệu huấn luyện). Mọi cấu hình và hai phép thử mức nền chạy XEN KẼ trên
cùng video để thời gian đo trong cùng trạng thái máy.

Tiêu chí (lần 2, sửa ngày 2026-12-07 SAU KHI thấy lần 1 trượt hết, xem docs/gd4/README.md):
- CHÍNH, mức gloss (giữ ngưỡng cũ): cùng dự đoán ≥ 95% cửa sổ và chuỗi gloss giống hệt ≥ 9/10 video, với mọi gói;
- keypoint: p95 sai số tay ≤ 1.2 × mức nền (tools.noise_floor: frame gốc so với chính nó qua JPEG 95 và dịch 1 px).
Chọn (quy tắc sửa 2026-12-11): trong các cấu hình đạt cả hai, một cấu hình chỉ được coi là NHANH HƠN khi chênh lệch
p50 (giải mã + MediaPipe) LỚN HƠN SAI SỐ ĐO (nửa khoảng tin cậy 95% bootstrap theo video của hiệu p50). Các cấu hình
không chậm hơn cấu hình nhanh nhất quá sai số đo coi là nhanh như nhau; trong nhóm đó chọn cấu hình có biên an toàn
gloss lớn nhất (chuỗi gloss giống, rồi cùng dự đoán, của gói kém nhất), rồi chất lượng JPEG cao hơn. Ngưỡng cũ (p95 ≤ 0.05, TB ≤ 0.02, tay khuất lệch
≤ 5%) vẫn được tính và ghi lại (`verdict_v1`).

Ghi chú: MediaPipe 1.3.0 (Tasks API) không còn `model_complexity`: `mp.solutions` đã bị gỡ, HolisticLandmarker
chỉ có một biến thể model. Vì vậy chỉ thử được độ phân giải và JPEG.

Kết quả: docs/gd4/live_configs.md và .json (lần 1 theo ngưỡng cũ: live_configs_v1.md/json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

from backend.live.frames import FrameConfig
from backend.recognition.bundle import configure_inference_threads
from tools.frame_variants import REFERENCE, load_videos, run_config, run_reference
from tools.mediapipe_parity import REPORT_DIR, THRESHOLDS, aggregate, compare_glosses, compare_keypoints, timing
from tools.noise_floor import FLOOR_FACTOR, HANDS, hand_p95, measure_floor

CONFIGS = [FrameConfig(w, h, q) for (w, h) in ((1280, 720), (640, 360), (480, 270)) for q in (None, 90, 80, 70)
           if not (w == 1280 and q is None)]
GLOSS = {"argmax": THRESHOLDS["argmax"], "sequence": THRESHOLDS["sequence"]}


def passes_v1(agg: dict[str, Any], gl: list[dict[str, Any]]) -> dict[str, bool]:
    """Ngưỡng cũ (lần 1), giữ để so sánh."""
    T = THRESHOLDS
    blocks = [b for b in agg["blocks"].values() if b["frames_compared"]]
    return {
        "mean": all(b["mean"] <= T["mean"] for b in blocks),
        "p95": all(b["p95"] <= T["p95"] for b in blocks),
        "lr": agg["lr_match"] >= T["lr"],
        "occlusion": agg["occlusion_mismatch"] <= T["occlusion"],
        **gloss_pass(gl),
    }


def gloss_pass(gl: list[dict[str, Any]]) -> dict[str, bool]:
    return {"argmax": all(g["argmax_agree"] >= GLOSS["argmax"] for g in gl),
            "sequence": all(g["same_sequence"] >= GLOSS["sequence"] * g["n_videos"] - 1e-9 for g in gl)}


def p50_error(a: dict[str, list[float]], b: dict[str, list[float]], n_boot: int = 2000, seed: int = 0) -> float:
    """Sai số đo của hiệu p50(a) - p50(b): nửa khoảng tin cậy 95% khi lấy mẫu lại theo VIDEO (bootstrap).

    Lấy mẫu lại theo video (không theo frame) vì frame trong một video không độc lập: cùng nội dung, cùng trạng thái
    máy lúc đo."""
    vids = sorted(set(a) & set(b))
    if len(vids) < 2:
        return float("inf")
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        pick = rng.choice(len(vids), size=len(vids), replace=True)
        diffs[i] = (np.median(np.concatenate([a[vids[j]] for j in pick]))
                    - np.median(np.concatenate([b[vids[j]] for j in pick])))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float((hi - lo) / 2)


def gloss_margin(r: dict[str, Any]) -> tuple[float, float]:
    """Biên an toàn gloss của gói kém nhất: (tỉ lệ chuỗi gloss giống, tỉ lệ cùng dự đoán)."""
    g = r["glosses"]
    return (min(x["same_sequence"] / x["n_videos"] for x in g), min(x["argmax_agree"] for x in g))


def select(configs: dict[str, dict[str, Any]], per_video_ms: dict[str, dict[str, list[float]]]) -> dict[str, Any]:
    """Quy tắc chọn: chỉ coi là nhanh hơn khi chênh lệch lớn hơn sai số đo; hòa thì chọn biên an toàn gloss lớn hơn."""
    ok = [k for k, r in configs.items() if r["pass"]]
    if not ok:
        return {"chosen": None, "fastest": None, "ties": [], "compared": []}
    fastest = min(ok, key=lambda k: configs[k]["total_ms"]["p50"])
    compared = []
    for k in ok:
        diff = configs[k]["total_ms"]["p50"] - configs[fastest]["total_ms"]["p50"]
        err = 0.0 if k == fastest else p50_error(per_video_ms[k], per_video_ms[fastest])
        compared.append({"config": k, "diff_ms": round(diff, 2), "error_ms": round(err, 2), "slower": diff > err})
    ties = [c["config"] for c in compared if not c["slower"]]
    chosen = max(ties, key=lambda k: (*gloss_margin(configs[k]), configs[k]["jpeg_quality"] or 101,
                                      configs[k]["width"]))
    return {"chosen": chosen, "fastest": fastest, "ties": ties, "compared": compared}


def passes(agg: dict[str, Any], gl: list[dict[str, Any]], threshold: float) -> dict[str, bool]:
    """Tiêu chí lần 2: mức gloss (chính) + p95 tay ≤ 1.2 × mức nền."""
    return {**gloss_pass(gl), "keypoint_p95": hand_p95(agg) <= threshold + 1e-12}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--configs", default=None, help="danh sách nhãn, ví dụ 640x360_q80,480x270_raw")
    ap.add_argument("--bundle", type=Path, action="append", help="mặc định: gói mới nhất mỗi kiến trúc")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    configure_inference_threads()
    from training.stress import latest_bundles

    configs = CONFIGS if args.configs is None else [c for c in CONFIGS if c.label in args.configs.split(",")]
    videos = load_videos(args.limit)
    bundles = args.bundle or latest_bundles()
    ref_ms: list[float] = []
    raws: dict[str, dict[str, np.ndarray]] = {c.label: {} for c in configs}
    per_video: dict[str, dict[str, Any]] = {c.label: {} for c in configs}
    mp_all: dict[str, list[float]] = {c.label: [] for c in configs}
    dec_all: dict[str, list[float]] = {c.label: [] for c in configs}
    per_video_ms: dict[str, dict[str, list[float]]] = {c.label: {} for c in configs}   # giải mã + MediaPipe
    sizes: dict[str, list[int]] = {c.label: [] for c in configs}
    for v in videos:
        # chạy XEN KẼ mọi cấu hình trên cùng video: thời gian đo trong cùng trạng thái điện năng của máy
        ms = run_reference(v)
        ref_ms += ms
        for cfg in configs:
            raw, mp_ms, dec_ms, sz = run_config(v, cfg)
            raws[cfg.label][v.id] = raw
            per_video[cfg.label][v.id] = compare_keypoints(v.py_raw, raw, v.aspect)
            mp_all[cfg.label] += mp_ms
            per_video_ms[cfg.label][v.id] = [a + b for a, b in zip(mp_ms, dec_ms)] if dec_ms else list(mp_ms)
            dec_all[cfg.label] += dec_ms
            sizes[cfg.label] += sz
        print(f"  {v.gloss}: xong ({len(v.ts)} frame, gốc p50 {np.median(ms):.0f} ms)")
    floor = measure_floor(videos)

    results: dict[str, Any] = {"reference": {"label": REFERENCE.label, "mediapipe_ms": timing(ref_ms)},
                               "noise_floor": floor, "criteria": {"gloss": GLOSS, "keypoint_p95": floor["threshold"],
                                                                  "factor": FLOOR_FACTOR, "old": THRESHOLDS},
                               "bundles": [b.name for b in bundles], "configs": {}}
    for cfg in configs:
        k = cfg.label
        agg = aggregate(per_video[k], videos)
        gl = [compare_glosses(b, videos, raws[k]) | {"arch": json.loads((b / "bundle.json").read_text("utf-8"))["arch"]}
              for b in bundles]
        total = [a + b for a, b in zip(mp_all[k], dec_all[k])] if dec_all[k] else mp_all[k]
        verdict = passes(agg, gl, floor["threshold"])
        results["configs"][k] = {
            "width": cfg.width, "height": cfg.height, "jpeg_quality": cfg.jpeg_quality,
            "mediapipe_ms": timing(mp_all[k]), "decode_ms": timing(dec_all[k]), "total_ms": timing(total),
            "jpeg_kb_mean": float(np.mean(sizes[k]) / 1024) if sizes[k] else None,
            "hand_p95": hand_p95(agg), "aggregate": agg,
            "glosses": [{x: g[x] for x in ("arch", "bundle", "argmax_agree", "same_sequence", "n_videos")} for g in gl],
            "verdict": verdict, "pass": all(verdict.values()),
            "verdict_v1": (v1 := passes_v1(agg, gl)), "pass_v1": all(v1.values()),
        }
        r = results["configs"][k]
        print(f"  {k}: p50 {r['total_ms']['p50']:.1f} ms, đạt={r['pass']} {verdict}")

    results["selection"] = select(results["configs"], per_video_ms)
    results["chosen"] = results["selection"]["chosen"]
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "live_configs.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_md(results, len(videos), sum(len(v.ts) for v in videos))
    print(f"Chọn: {results['chosen']}")
    return 0


def write_md(res: dict[str, Any], n_videos: int, n_frames: int) -> None:
    ref = res["reference"]["mediapipe_ms"]
    fl = res["noise_floor"]
    md = ["# GĐ4: chọn cấu hình frame cho pipeline live (tiêu chí lần 2)", "",
          "Sinh tự động bởi `python -m tools.live_configs`. So với cấu hình gốc **1280×720 không nén** "
          f"(cách trích dữ liệu huấn luyện; MediaPipe p50 {ref['p50']:.0f} ms), {n_videos} video QIPEDC, {n_frames} frame, "
          f"gói {', '.join(f'`{b}`' for b in res['bundles'])}.", "",
          "Tiêu chí (sửa 2026-12-07 sau khi lần 1 trượt hết, lý do: docs/gd4/README.md; lần 1: `live_configs_v1.md`):",
          f"- **chính, mức gloss** (ngưỡng cũ): cùng dự đoán ≥ {GLOSS['argmax']:.0%} cửa sổ, chuỗi gloss giống hệt "
          f"≥ {GLOSS['sequence'] * 10:g}/10 video, mọi gói;",
          f"- **keypoint**: p95 tay ≤ {fl['factor']:g} × mức nền = {fl['factor']:g} × {fl['floor']:.4f} = "
          f"**{fl['threshold']:.4f}** (mức nền: "
          + ", ".join(f"{p['description']} {p['hand_p95']:.4f}" for p in fl["probes"].values()) + ").",
          "- chọn (sửa 2026-12-11): chỉ coi là **nhanh hơn khi chênh lệch lớn hơn sai số đo** (nửa khoảng tin cậy 95% "
          "bootstrap theo video của hiệu p50 giải mã + MediaPipe); các cấu hình đạt mà không chậm hơn cấu hình nhanh nhất "
          "quá sai số đo coi là nhanh như nhau, trong đó chọn biên an toàn gloss lớn nhất, rồi JPEG chất lượng cao hơn.",
          "",
          "MediaPipe 1.3.0 không có `model_complexity` (Tasks API, một biến thể model), nên chỉ thử độ phân giải và JPEG.",
          "", "| cấu hình | JPEG KB | giải mã + MediaPipe p50 ms | MediaPipe p50 ms | giải mã ms | p95 tay | TB tay | "
          "tay khuất lệch | cùng dự đoán (mỗi gói) | chuỗi gloss giống (mỗi gói) | p95 tay ≤ ngưỡng | đạt (mới) | đạt (cũ) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res["configs"].items():
        b = r["aggregate"]["blocks"]
        hand_mean = max(b[h].get("mean", 0) for h in HANDS)
        g = r["glosses"]
        v = r["verdict"]
        jpeg_kb = "" if r["jpeg_kb_mean"] is None else f"{r['jpeg_kb_mean']:.0f}"
        md.append(f"| {'**' + k + '**' if k == res['chosen'] else k} | "
                  f"{jpeg_kb} | {r['total_ms']['p50']:.1f} | "
                  f"{r['mediapipe_ms']['p50']:.1f} | {r['decode_ms']['p50']:.1f} | {r['hand_p95']:.4f} | {hand_mean:.4f} | "
                  f"{r['aggregate']['occlusion_mismatch']:.1%} | "
                  + " · ".join(f"{x['arch']} {x['argmax_agree']:.0%}" for x in g) + " | "
                  + " · ".join(f"{x['arch']} {x['same_sequence']}/{x['n_videos']}" for x in g)
                  + f" | {'✅' if v['keypoint_p95'] else '❌'} | {'✅' if r['pass'] else '❌'} | "
                  f"{'✅' if r['pass_v1'] else '❌'} |")
    sel = res.get("selection") or {}
    if sel.get("compared"):
        md += ["", f"So với cấu hình đạt nhanh nhất (`{sel['fastest']}`):", "",
               "| cấu hình | chậm hơn (ms, p50) | sai số đo (ms) | coi là chậm hơn |", "|---|---|---|---|"]
        md += [f"| {c['config']} | {c['diff_ms']:.2f} | {c['error_ms']:.2f} | {'có' if c['slower'] else 'không'} |"
               for c in sel["compared"]]
    md += ["", f"**Chọn:** `{res['chosen']}` (nhanh như nhau trong sai số đo: "
               f"{', '.join(f'`{k}`' for k in sel.get('ties', []))}; chọn biên an toàn gloss lớn nhất)."
           if res["chosen"] else "**Không cấu hình nào đạt tiêu chí mới.**", ""]
    (REPORT_DIR / "live_configs.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
