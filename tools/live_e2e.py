"""GĐ4: đo FPS thực tế của pipeline live trên máy này (đầu-cuối: trình duyệt -> WebSocket -> MediaPipe -> gloss -> câu).

    python -m tools.live_e2e                    # 45 s, giao diện đã build (frontend/dist)
    python -m tools.live_e2e --seconds 90 --headed

Camera là camera GIẢ của Chrome phát lại các video QIPEDC (file .y4m tạm trong thư mục tạm của hệ điều hành, xóa
khi xong), ghép thành câu, có khoảng nghỉ 2 s giữa các câu. Không dùng webcam thật. Backend là máy chủ live thật
(127.0.0.1, cổng ngẫu nhiên), LLM luôn ở chế độ mock (không tốn token).

Kết quả: docs/gd4/live_e2e.md và .json (FPS camera, FPS gửi, FPS xử lý, frame bỏ, MediaPipe ms, các câu).
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import ROOT, get_settings
from data_collection.download_references import DEFAULT_OUT as REF_DIR
from tools.mediapipe_parity import REPORT_DIR, iter_frames

SENTENCES = [["chúng tôi", "đi học"], ["bạn", "hiểu"], ["mẹ", "sức khỏe"], ["tạm biệt"]]
FPS = 30
PAUSE_S = 2.0


def write_y4m(path: Path, width: int, height: int) -> list[list[str]]:
    from backend.vocab import load_vocab

    vocab = load_vocab()
    with path.open("wb") as f:
        f.write(f"YUV4MPEG2 W{width} H{height} F{FPS}:1 Ip A1:1 C420jpeg\n".encode())

        def put(bgr: np.ndarray) -> None:
            f.write(b"FRAME\n")
            f.write(cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA),
                                 cv2.COLOR_BGR2YUV_I420).tobytes())

        last = None
        for sent in SENTENCES:
            for g in sent:
                for frame in iter_frames(REF_DIR / "videos" / vocab.find(g).qipedc.filename):
                    put(frame)
                    last = frame
            for _ in range(int(PAUSE_S * FPS)):     # đứng yên: hết câu
                put(last)
    return SENTENCES


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=int, default=45)
    ap.add_argument("--width", type=int, default=1280, help="cỡ camera giả (mặc định khớp LIVE_WIDTH × LIVE_HEIGHT)")
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    if not (ROOT / "frontend" / "dist" / "index.html").exists():
        raise SystemExit("chưa build giao diện: cd frontend && npm run build")

    import uvicorn

    from backend.live.server import create_app

    port = free_port()
    trace_path = Path(tempfile.gettempdir()) / f"visign_e2e_trace_{port}.jsonl"
    settings = get_settings().model_copy(update={"mock_llm": True, "live_port": port, "live_trace_path": trace_path})
    server = uvicorn.Server(uvicorn.Config(create_app(settings), host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.1)

    with tempfile.TemporaryDirectory(prefix="visign_e2e_") as tmp:
        y4m = Path(tmp) / "camera.y4m"
        write_y4m(y4m, args.width, args.height)
        cmd = ["node", str(ROOT / "frontend" / "e2e" / "live_e2e.mjs"), f"http://127.0.0.1:{port}/?autostart=1",
               str(y4m), str(args.seconds)] + (["--headed"] if args.headed else [])
        out = subprocess.run(cmd, cwd=ROOT / "frontend", capture_output=True, text=True, encoding="utf-8")
    server.should_exit = True
    line = next((x for x in out.stdout.splitlines() if x.startswith("__RESULT__")), None)
    if line is None:
        print(out.stdout[-2000:], out.stderr[-2000:])
        raise SystemExit("kiểm thử đầu-cuối lỗi")
    res: dict[str, Any] = json.loads(line[len("__RESULT__"):])
    series = [x for x in res["series"][5:] if x["server"] and x["client"]]    # bỏ 5 s khởi động
    last = res["series"][-1]["server"] or {}

    def stat(key: str, src: str) -> dict[str, float]:
        xs = [float(x[src][key]) for x in series if x[src].get(key) is not None]
        return {"mean": float(np.mean(xs)) if xs else 0.0, "min": float(np.min(xs)) if xs else 0.0,
                "max": float(np.max(xs)) if xs else 0.0}

    summary = {
        "seconds": args.seconds, "camera": f"{args.width}x{args.height}@{FPS} (Chrome fake camera)",
        "frame_config": {"width": settings.live_width, "height": settings.live_height,
                         "jpeg_quality": settings.live_jpeg_quality, "max_fps": settings.live_max_fps},
        "fps_camera": stat("fps_camera", "client"), "fps_sent": stat("fps_sent", "client"),
        "fps_processed": stat("fps_processed", "server"), "mediapipe_ms_p50": stat("mediapipe_ms_p50", "server"),
        "mediapipe_ms_p95": stat("mediapipe_ms_p95", "server"),
        "frames_received": last.get("frames_received"), "frames_processed": last.get("frames_processed"),
        "frames_dropped_backend": last.get("frames_dropped"),
        "frames_skipped_browser": (res["series"][-1]["client"] or {}).get("skipped"),
        "keypoint_rejected": last.get("keypoint_rejected"), "keypoint_total": last.get("keypoint_total"),
        "expected_sentences": SENTENCES,
        "sentences": [{"glosses": s["glosses"], "sentence_vi": s["sentence_vi"], "source": s["source"]}
                      for s in reversed(res["sentences"])],
        "page_errors": res["errors"],
        "stages_ms": last.get("stages_ms", {}),
        "client_encode_ms_p50": stat("encode_ms_p50", "client"),
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "live_e2e.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    f = summary
    md = ["# GĐ4: FPS thực tế của pipeline live (đầu-cuối)", "",
          f"Sinh tự động bởi `python -m tools.live_e2e`. Chrome headless, camera giả {f['camera']} phát lại video QIPEDC "
          f"({' / '.join(' + '.join(x) for x in SENTENCES)}, nghỉ {PAUSE_S:g} s giữa các câu), {args.seconds} s; "
          f"frame gửi {f['frame_config']['width']}×{f['frame_config']['height']} JPEG q{f['frame_config']['jpeg_quality']}, "
          f"tối đa {f['frame_config']['max_fps']:g} FPS; LLM mock. Bỏ 5 s đầu.", "",
          "| chỉ số | TB | min | max |", "|---|---|---|---|"]
    for k, name in (("fps_camera", "FPS camera"), ("fps_sent", "FPS trình duyệt gửi"), ("fps_processed", "FPS backend xử lý"),
                    ("mediapipe_ms_p50", "MediaPipe p50 ms"), ("mediapipe_ms_p95", "MediaPipe p95 ms")):
        md.append(f"| {name} | {f[k]['mean']:.1f} | {f[k]['min']:.1f} | {f[k]['max']:.1f} |")
    md.append(f"| nén JPEG ở trình duyệt (p50) ms | {f['client_encode_ms_p50']['mean']:.1f} | "
              f"{f['client_encode_ms_p50']['min']:.1f} | {f['client_encode_ms_p50']['max']:.1f} |")
    from backend.live.pipeline import STAGES

    md += ["", "Thời gian từng bước ở backend (200 frame gần nhất lúc kết thúc, ms):", "", "| bước | p50 | p95 |",
           "|---|---|---|"]
    md += [f"| {label} | {f['stages_ms'][k]['p50']} | {f['stages_ms'][k]['p95']} |"
           for k, label in STAGES.items() if k in f["stages_ms"]]
    md += ["", f"Frame: backend nhận {f['frames_received']}, xử lý {f['frames_processed']}, bỏ ở backend "
           f"{f['frames_dropped_backend']}, bỏ ở trình duyệt {f['frames_skipped_browser']}; keypoint bị cổng xác thực loại "
           f"{f['keypoint_rejected']}/{f['keypoint_total']}.", "", "## Câu nhận được", "",
           "| gloss | câu | nguồn |", "|---|---|---|"]
    md += [f"| {' '.join(s['glosses'])} | {s['sentence_vi']} | {s['source']} |" for s in f["sentences"]]
    md += ["", "Mô hình bootstrap đã học chính các video này, nên câu đúng ở đây chỉ chứng tỏ pipeline chạy thông, "
           "không phải độ chính xác thật. **Chưa test với webcam thật**: hướng dẫn tự chạy ở [webcam.md](webcam.md)."]
    (REPORT_DIR / "live_e2e.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
