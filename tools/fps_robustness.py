"""GĐ4: chuỗi gloss có giữ nguyên khi pipeline live chỉ đạt khoảng 10 FPS không?

    python -m tools.fps_robustness                                   # các gói mới nhất, 10 FPS
    python -m tools.fps_robustness --bundle models/recognizer/A --bundle models/recognizer/B --fps 8,10,15

Với mỗi video QIPEDC (10 video của bài so khớp):
- FPS gốc: mọi frame -> cấu hình frame live (thu nhỏ + JPEG) -> MediaPipe -> OnlineRecognizer.
- N FPS: chỉ các frame tại mốc 1000/N ms (MediaPipe chạy lại TỪ ĐẦU trên đúng các frame đó, vì chế độ VIDEO bám
  theo frame trước nên thưa frame cũng làm keypoint khác đi) -> OnlineRecognizer.
So chuỗi gloss phát ra và so với nhãn đúng. Mô hình bootstrap đã học chính các video này, nên đây là kiểm tra
độ bền khi đổi FPS, không phải độ chính xác trên người ký mới.

Kết quả: docs/gd4/fps_robustness.md và .json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.keypoints.normalize import join_raw
from backend.live.frames import FrameConfig, prepare
from backend.recognition.bundle import configure_inference_threads, load_bundle
from backend.recognition.online import OnlineRecognizer
from data_collection.extractor import HolisticExtractor
from tools.mediapipe_parity import REPORT_DIR, VIDEOS, iter_frames


def chosen_config() -> FrameConfig:
    path = REPORT_DIR / "live_configs.json"
    if path.exists():
        res = json.loads(path.read_text(encoding="utf-8"))
        if res.get("chosen"):
            c = res["configs"][res["chosen"]]
            return FrameConfig(c["width"], c["height"], c["jpeg_quality"])
    return FrameConfig()


def keypoints(frames: list[np.ndarray], ts: list[int], cfg: FrameConfig) -> np.ndarray:
    with HolisticExtractor() as ex:
        return np.stack([join_raw(ex.process(prepare(f, cfg), t)) for f, t in zip(frames, ts)])


def pick(ts: list[int], fps: float) -> list[int]:
    """Chỉ số frame tại các mốc 1000/fps ms (frame đầu tiên không sớm hơn mốc)."""
    step, out, mark = 1000.0 / fps, [], float(ts[0])
    for i, t in enumerate(ts):
        if t >= mark:
            out.append(i)
            mark += step
    return out


def emitted(predictor: Any, raw: np.ndarray, ts: list[int], aspect: float) -> list[str]:
    rec = OnlineRecognizer(predictor, aspect=aspect)
    out = []
    for frame, t in zip(raw, ts):
        p = rec.push(frame, t)
        if p is not None:
            out.append(p.gloss)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, action="append")
    ap.add_argument("--fps", default="10")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="fps_robustness")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    configure_inference_threads()
    from backend.vocab import load_vocab
    from data_collection.download_references import DEFAULT_OUT as REF_DIR
    from training.stress import latest_bundles

    cfg = chosen_config()
    rates = [float(x) for x in args.fps.split(",")]
    predictors = [load_bundle(b) for b in (args.bundle or latest_bundles())]
    vocab = load_vocab()
    rows: dict[str, Any] = {}
    for gloss, kind in VIDEOS[: args.limit]:
        e = vocab.find(gloss)
        path = REF_DIR / "videos" / e.qipedc.filename
        cap = cv2.VideoCapture(str(path))
        fps0 = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.release()
        frames = list(iter_frames(path))
        ts = [int(round(i * 1000 / fps0)) for i in range(len(frames))]
        aspect = cfg.width / cfg.height
        runs = {"gốc": (keypoints(frames, ts, cfg), ts)}
        for r in rates:
            idx = pick(ts, r)
            sub_ts = [ts[i] for i in idx]
            runs[f"{r:g} FPS"] = (keypoints([frames[i] for i in idx], sub_ts, cfg), sub_ts)
        rows[e.gloss] = {"kind": kind, "fps_source": fps0,
                         "sequences": {p.config.version: {name: emitted(p, raw, t, aspect) for name, (raw, t) in runs.items()}
                                       for p in predictors}}
        print(f"  {e.gloss}: " + "; ".join(f"{v.split('-')[0]} {s}" for v, s in rows[e.gloss]["sequences"].items()))

    summary: dict[str, Any] = {"frame_config": cfg.label, "rates": rates, "videos": rows, "bundles": {}}
    for p in predictors:
        v = p.config.version
        s: dict[str, Any] = {}
        for r in rates:
            name = f"{r:g} FPS"
            s[name] = {
                "same_as_native": sum(rows[g]["sequences"][v][name] == rows[g]["sequences"][v]["gốc"] for g in rows),
                "correct": sum(rows[g]["sequences"][v][name] == [g] for g in rows),
            }
        s["gốc"] = {"correct": sum(rows[g]["sequences"][v]["gốc"] == [g] for g in rows)}
        summary["bundles"][v] = s
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{args.out}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    n = len(rows)
    md = ["# GĐ4: chuỗi gloss khi pipeline live chạy ở FPS thấp", "",
          f"Sinh tự động bởi `python -m tools.fps_robustness`. Cấu hình frame live: `{cfg.label}`. {n} video QIPEDC; "
          "MediaPipe chạy lại trên đúng các frame được giữ. Mô hình bootstrap đã học chính các video này: "
          "đây là kiểm tra độ bền khi đổi FPS, không phải độ chính xác trên người ký mới.", "",
          "| gói | " + " | ".join(f"{r:g} FPS: giống FPS gốc" for r in rates) + " | "
          + " | ".join(f"{r:g} FPS: đúng nhãn" for r in rates) + " | FPS gốc: đúng nhãn |",
          "|---|" + "---|" * (2 * len(rates) + 1)]
    for v, s in summary["bundles"].items():
        md.append(f"| `{v}` | " + " | ".join(f"{s[f'{r:g} FPS']['same_as_native']}/{n}" for r in rates) + " | "
                  + " | ".join(f"{s[f'{r:g} FPS']['correct']}/{n}" for r in rates) + f" | {s['gốc']['correct']}/{n} |")
    md += ["", "## Theo video", "", "| gloss | loại | " + " | ".join(
        f"`{p.config.version.split('-')[0]}…{p.config.version[-4:]}` gốc → " + " / ".join(f"{r:g}" for r in rates)
        for p in predictors) + " |", "|---|---|" + "---|" * len(predictors)]
    for g, row in rows.items():
        cells = []
        for p in predictors:
            seq = row["sequences"][p.config.version]
            cells.append(" → ".join(" ".join(seq[k]) or "∅" for k in seq))
        md.append(f"| {g} | {row['kind']} | " + " | ".join(cells) + " |")
    (REPORT_DIR / f"{args.out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Báo cáo: {REPORT_DIR / (args.out + '.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
