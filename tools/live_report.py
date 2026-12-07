"""Tóm tắt trace của phiên live gần nhất (FPS, frame bỏ, thời gian từng bước, ghép câu) để gửi lại.

    python -m tools.live_report                  # phiên gần nhất trong LIVE_TRACE_PATH (mặc định logs/live_trace.jsonl)
    python -m tools.live_report --all            # mọi phiên
    python -m tools.live_report --out docs/gd4/webcam_report.md

Trace chỉ có số liệu (không có frame, keypoint, gloss hay câu tiếng Việt), nên bản tóm tắt an toàn để gửi.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from typing import Any

from backend.live.pipeline import STAGES


def load(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in rows if r.get("session.id")]


def summarize(rows: list[dict[str, Any]]) -> list[str]:
    sid = rows[0]["session.id"]
    last = rows[-1]
    stats = [r for r in rows if r["span"] in ("live_stats", "session_end")]
    sentences = [r for r in rows if r["span"] == "compose_sentence"]

    def med(key: str) -> str:
        xs = [r[key] for r in stats if isinstance(r.get(key), (int, float)) and r[key] > 0]
        return f"{median(xs):.1f}" if xs else "–"

    rej = f"{last['keypoint.rejected'] / last['keypoint.total']:.1%}" if last.get("keypoint.total") else "–"
    drop = last["frames.dropped"] / last["frames.received"] if last.get("frames.received") else 0.0
    md = [f"## Phiên `{sid}` ({rows[0]['ts']} → {last['ts']}, {last.get('session.seconds', 0):.0f} s)", "",
          f"- mô hình `{last.get('model.version')}`, cấu hình frame `{last.get('frame.config')}`, frame thật "
          f"{last.get('frame.width')}×{last.get('frame.height')}",
          f"- FPS (trung vị các mục 10 s): camera {med('client.fps_camera')}, trình duyệt gửi {med('client.fps_sent')}, "
          f"backend xử lý {med('fps.processed')}",
          f"- frame: nhận {last.get('frames.received')}, xử lý {last.get('frames.processed')}, bỏ ở backend "
          f"{last.get('frames.dropped')} ({drop:.0%}), bỏ ở trình duyệt {last.get('client.skipped')}, lỗi giải mã "
          f"{last.get('frames.decode_errors')}",
          f"- keypoint bị cổng xác thực loại: {rej}; số câu: {last.get('sentences')}", "",
          "| bước | p50 ms | p95 ms |", "|---|---|---|",
          f"| nén JPEG (trình duyệt) | {last.get('client.encode_ms_p50', '–')} | |"]
    for k, label in STAGES.items():
        if f"stage.{k}.ms_p50" in last:
            md.append(f"| {label} | {last[f'stage.{k}.ms_p50']} | {last[f'stage.{k}.ms_p95']} |")
    if sentences:
        src: dict[str, int] = {}
        for r in sentences:
            src[r.get("compose.source", "?")] = src.get(r.get("compose.source", "?"), 0) + 1
        lat = [r["compose.latency_ms"] for r in sentences if r.get("compose.latency_ms") is not None]
        md += ["", f"Ghép câu: {len(sentences)} câu, nguồn {src}, LLM `{sentences[-1].get('llm.backend')}` "
               f"`{sentences[-1].get('llm.model')}`, độ trễ ghép p50 {median(lat):.0f} ms" if lat else "",
               f"Kết thúc câu: " + ", ".join(f"{k} ×{sum(r.get('sentence.end_reason') == k for r in sentences)}"
                                            for k in ("pause", "button", "max_glosses"))]
    return md + [""]


def main(argv: list[str] | None = None) -> int:
    from backend.config import get_settings

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trace", type=Path, default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    rows = load(args.trace or get_settings().live_trace_path)
    if not rows:
        raise SystemExit("chưa có trace phiên live nào (chạy python -m backend.live, bật camera ít nhất 10 s)")
    order: list[str] = []
    for r in rows:
        if r["session.id"] not in order:
            order.append(r["session.id"])
    md = ["# ViSign: tóm tắt phiên live", ""]
    for sid in order if args.all else order[-1:]:
        md += summarize([r for r in rows if r["session.id"] == sid])
    text = "\n".join(md)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
