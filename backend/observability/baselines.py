"""Mốc so sánh cho dashboard GĐ5, đọc từ các báo cáo đã có (không đo lại):

- docs/gd4/parity_*.json: MediaPipe Python CPU / web CPU / web GPU (p50, p95, FPS) ở từng độ phân giải;
- docs/gd4/live_e2e.json: đầu-cuối với camera giả của Chrome (FPS, frame bỏ, thời gian từng bước);
- logs/webcam_report.md: phiên webcam thật gần nhất (sinh bởi tools.live_report; nằm trong logs/, không commit).

Thiếu file nào thì bỏ mốc đó (dashboard ghi "chưa có").
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.config import ROOT
from backend.live.pipeline import STAGES

GD4 = ROOT / "docs" / "gd4"
WEBCAM_REPORT = ROOT / "logs" / "webcam_report.md"
_LABEL_TO_STAGE = {v: k for k, v in STAGES.items()}


def _num(s: str) -> float | None:
    try:
        return float(s.strip().rstrip("%").replace(",", "."))
    except ValueError:
        return None


def parity(folder: Path = GD4) -> list[dict[str, Any]]:
    out = []
    for p in sorted(folder.glob("parity_*.json")):
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        res = p.stem.removeprefix("parity_")
        for impl, t in d.get("timing", {}).items():
            out.append({"source": p.name, "resolution": res, "impl": impl, "mediapipe_ms_p50": round(t["p50"], 1),
                        "mediapipe_ms_p95": round(t["p95"], 1), "fps": round(t["fps"], 1)})
    return out


def live_e2e(path: Path = GD4 / "live_e2e.json") -> dict[str, Any] | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    rec = d.get("frames_received") or 0
    return {
        "source": path.name, "camera": d.get("camera"), "frame_config": d.get("frame_config"),
        "fps_processed": round(d["fps_processed"]["mean"], 1), "fps_sent": round(d["fps_sent"]["mean"], 1),
        "mediapipe_ms_p50": round(d["mediapipe_ms_p50"]["mean"], 1),
        "drop_rate": round(d["frames_dropped_backend"] / rec, 3) if rec else None,
        "stages_ms": {k: {"p50": v["p50"], "p95": v["p95"]} for k, v in d.get("stages_ms", {}).items()},
    }


def webcam(path: Path = WEBCAM_REPORT) -> dict[str, Any] | None:
    """Đọc bảng của tools.live_report (phiên đầu tiên trong file)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None
    out: dict[str, Any] = {"source": f"logs/{path.name}", "stages_ms": {}}
    if m := re.search(r"## Phiên `([^`]+)` \(([^ ]+) →", text):
        out["session"], out["started"] = m.group(1), m.group(2)
    if m := re.search(r"cấu hình frame `([^`]+)`", text):
        out["frame_config"] = m.group(1)
    if m := re.search(r"camera ([\d.]+), trình duyệt gửi ([\d.]+), backend xử lý ([\d.]+)", text):
        out["fps_camera"], out["fps_sent"], out["fps_processed"] = (float(x) for x in m.groups())
    if m := re.search(r"nhận (\d+), xử lý (\d+), bỏ ở backend (\d+) \((\d+)%\)", text):
        out["frames_received"], out["frames_processed"], out["frames_dropped"] = (int(x) for x in m.groups()[:3])
        out["drop_rate"] = round(int(m.group(3)) / max(1, int(m.group(1))), 3)
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0] in _LABEL_TO_STAGE:
            p50, p95 = _num(cells[1]), _num(cells[2])
            if p50 is not None:
                out["stages_ms"][_LABEL_TO_STAGE[cells[0]]] = {"p50": p50, "p95": p95}
    return out if out["stages_ms"] else None


def load_baselines() -> dict[str, Any]:
    return {"parity": parity(), "live_e2e": live_e2e(), "webcam": webcam()}
