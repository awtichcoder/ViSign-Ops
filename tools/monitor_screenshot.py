"""GĐ5: chạy pipeline live đầy đủ với camera giả của Chrome và chụp dashboard giám sát (+ Phoenix nếu đang chạy).

    python -m tools.monitor_screenshot                 # 60 s
    python -m tools.monitor_screenshot --seconds 90

Giống tools.live_e2e (MediaPipe thật, gói mô hình thật, camera giả phát lại video QIPEDC, file .y4m tạm), LLM mock
với kịch bản lỗi xen kẽ để dashboard có retry/lỗi format/lỗi semantic/fallback:
    ok, bad_json, ok, reinterpret, ok, ok, api_error
Ảnh: docs/gd5/dashboard_fake_camera.png, phoenix_traces.png, phoenix_sentence_trace.png; số liệu lúc chụp:
docs/gd5/dashboard_fake_camera.json. Không chụp trang live (có video tham chiếu QIPEDC).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from backend.config import ROOT, get_settings
from tools.live_e2e import free_port, write_y4m
from tools.phoenix_local import port_open

OUT = ROOT / "docs" / "gd5"
FAULTS = "ok,bad_json,ok,reinterpret,ok,ok,api_error"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=60)
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    if not (ROOT / "frontend" / "dist" / "monitor.html").exists():
        raise SystemExit("chưa build giao diện: cd frontend && npm run build")
    import uvicorn

    from backend.live.server import create_app

    port = free_port()
    tmp = Path(tempfile.mkdtemp(prefix="visign_monitor_"))
    phoenix = port_open(6006)
    settings = get_settings().model_copy(update={
        "mock_llm": True, "llm_mock_faults": FAULTS, "live_port": port, "live_trace_path": tmp / "trace.jsonl",
        "alert_log_path": tmp / "alerts.jsonl", "monitor_state_path": tmp / "daily.json",
        "compose_log_path": tmp / "compose.jsonl", "tracing_enabled": phoenix})
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="visign_cam_") as cam:
        y4m = Path(cam) / "camera.y4m"
        write_y4m(y4m, 1280, 720)
        cmd = ["node", str(ROOT / "frontend" / "e2e" / "monitor_shots.mjs"), f"http://127.0.0.1:{port}", str(y4m),
               str(args.seconds), str(OUT)] + (["http://127.0.0.1:6006/"] if phoenix else [])
        out = subprocess.run(cmd, cwd=ROOT / "frontend", capture_output=True, text=True, encoding="utf-8")
    server.should_exit = True
    line = next((x for x in out.stdout.splitlines() if x.startswith("__RESULT__")), None)
    if line is None:
        print(out.stdout[-3000:], out.stderr[-3000:])
        raise SystemExit("chụp dashboard lỗi")
    res = json.loads(line[len("__RESULT__"):])
    snap = res["snap"] or {}
    snap.pop("history", None)
    (OUT / "dashboard_fake_camera.json").write_text(json.dumps(snap, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"ảnh: {OUT}/dashboard_fake_camera.png" + (", phoenix_traces.png, phoenix_sentence_trace.png" if phoenix else
                                                     " (Phoenix không chạy: bỏ ảnh Phoenix)"))
    print("lỗi trang:", res["errors"] or "không")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
