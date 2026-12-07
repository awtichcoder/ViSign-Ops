"""GĐ4 bước 1: kiểm tra so khớp MediaPipe bản web (trình duyệt) và bản Python (docs/gd4_notes.md §2).

    python -m tools.mediapipe_parity                    # CPU và GPU (WebGL) trên Chrome headless
    python -m tools.mediapipe_parity --delegates CPU --headed
    python -m tools.mediapipe_parity --scale 0.5         # 640x360, gần độ phân giải webcam

Cách làm:
1. Bản Python: `HolisticExtractor` chạy trên từng frame của 10 video QIPEDC (giải mã bằng OpenCV).
2. Bản web: server cục bộ (127.0.0.1) gửi ĐÚNG các frame đó (RGBA thô, cùng mốc thời gian) cho trang
   frontend/parity/ chạy `HolisticLandmarker` của @mediapipe/tasks-vision trong Chrome (playwright-core).
   Trang chuyển kết quả bằng chính hàm sẽ dùng trong giao diện (frontend/src/mediapipe/keypoints.js), backend
   nhận qua `KeypointMessage` rồi `join_raw`: kiểm tra luôn cả đường đi của dữ liệu thật.
3. So sánh keypoint sau chuẩn hóa, trái/phải, tay bị khuất, khối thiếu; rồi so gloss mô hình dự đoán.

Kết quả: docs/gd4/parity.md và parity.json (chỉ số liệu tổng hợp). Mảng keypoint ghi vào data/parity/ (không commit).
Chỉ dùng video tham chiếu công khai; không có frame nào rời khỏi máy.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.keypoints.message import KeypointMessage
from backend.keypoints.normalize import join_raw, normalize_raw_sequence
from backend.recognition.bundle import StreamParams, configure_inference_threads, load_bundle
from backend.recognition.online import OnlineRecognizer
from backend.vocab import load_vocab
from data_collection.download_references import DEFAULT_OUT as REF_DIR
from data_collection.extractor import MODEL_PATH, HolisticExtractor, ensure_model

ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DATA_OUT = ROOT / "data" / "parity"
REPORT_DIR = ROOT / "docs" / "gd4"

# 10 video, đủ các loại khó (docs/gd4_notes.md §2)
VIDEOS: list[tuple[str, str]] = [
    ("tạm biệt", "hai tay"), ("chúng tôi", "hai tay"), ("sức khỏe", "hai tay"), ("đồ ăn", "hai tay, gần mặt"),
    ("ông bà", "tay chạm mặt"), ("hiểu", "tay chạm mặt"), ("chị", "hai tay, chạm mặt"),
    ("bốn", "tay ra khỏi khung, gần mặt"), ("đi", "tay ra khỏi khung"), ("bố", "23.98 fps, ra khỏi khung"),
]

THRESHOLDS = {"mean": 0.02, "p95": 0.05, "order_ratio": 5.0, "lr": 1.0, "occlusion": 0.05, "missing_block": 1.0,
              "argmax": 0.95, "sequence": 0.9}     # sequence: tỷ lệ video (9/10)
BLOCKS = {"pose": (L.RAW_POSE, L.POSE_UPPER_N), "face": (L.RAW_FACE, L.FACE_MESH_N),
          "left_hand": (L.RAW_LEFT, L.HAND_N), "right_hand": (L.RAW_RIGHT, L.HAND_N)}
FEAT_BLOCKS = {"pose": (L.FEAT_POSE, L.POSE_UPPER_N), "face": (L.FEAT_FACE, L.FACE_SUBSET_N),
               "left_hand": (L.FEAT_LEFT, L.HAND_N), "right_hand": (L.FEAT_RIGHT, L.HAND_N)}


# ---- video -------------------------------------------------------------------------------------------

@dataclass
class Video:
    id: str
    gloss: str
    kind: str
    path: Path
    fps: float = 0.0
    w: int = 0
    h: int = 0
    ts: list[int] = field(default_factory=list)
    crc: list[int] = field(default_factory=list)       # để chắc chắn web nhận đúng frame Python đã xử lý
    py_raw: np.ndarray | None = None
    py_ms: list[float] = field(default_factory=list)

    @property
    def aspect(self) -> float:
        return self.w / self.h


SCALE = 1.0      # đặt bởi --scale: thu nhỏ frame (INTER_AREA) TRƯỚC khi đưa vào cả hai bản


def iter_frames(path: Path):  # noqa: ANN201
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"không mở được {path}")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if SCALE != 1.0:
                frame = cv2.resize(frame, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
            yield frame
    finally:
        cap.release()


def python_pass(v: Video) -> None:
    cap = cv2.VideoCapture(str(v.path))
    v.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    rows = []
    with HolisticExtractor() as ex:
        for i, frame in enumerate(iter_frames(v.path)):
            v.h, v.w = frame.shape[:2]
            ts = int(round(i * 1000 / v.fps))           # giống data_collection/extract_videos.py
            t0 = time.perf_counter()
            parts = ex.process(frame, ts)
            v.py_ms.append((time.perf_counter() - t0) * 1000)
            rows.append(join_raw(parts))
            v.ts.append(ts)
            v.crc.append(zlib.crc32(frame.tobytes()))
    v.py_raw = np.stack(rows)


# ---- server cục bộ cho trang web ------------------------------------------------------------------------

STATIC_ROOTS = [FRONTEND / "parity", FRONTEND / "src", FRONTEND / "node_modules" / "@mediapipe" / "tasks-vision"]
MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript",
        ".wasm": "application/wasm", ".task": "application/octet-stream", ".map": "application/json"}


class ParityServer(ThreadingHTTPServer):
    def __init__(self, videos: list[Video]) -> None:
        super().__init__(("127.0.0.1", 0), Handler)
        self.videos = {v.id: v for v in videos}
        self.order = [v.id for v in videos]
        self.results: dict[tuple[str, str], dict[str, Any]] = {}
        self.crc_mismatch = 0
        self._lock = threading.Lock()
        self._cur: tuple[str, int, Any] | None = None     # (video, frame kế tiếp, iterator)

    def frame(self, vid: str, i: int) -> bytes:
        with self._lock:
            if self._cur is None or self._cur[0] != vid or self._cur[1] != i:
                it = iter_frames(self.videos[vid].path)
                for _ in range(i):
                    next(it)
                self._cur = (vid, i, it)
            frame = next(self._cur[2])
            self._cur = (vid, i + 1, self._cur[2])
        if zlib.crc32(frame.tobytes()) != self.videos[vid].crc[i]:
            self.crc_mismatch += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA).tobytes()


class Handler(BaseHTTPRequestHandler):
    server: ParityServer

    def log_message(self, *_: object) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        u = urlparse(self.path)
        if u.path == "/api/videos":
            data = [{"id": v.id, "n": len(v.ts), "w": v.w, "h": v.h, "ts": v.ts}
                    for v in (self.server.videos[k] for k in self.server.order)]
            return self._send(200, json.dumps(data).encode(), "application/json")
        if u.path == "/api/frame":
            q = parse_qs(u.query)
            return self._send(200, self.server.frame(q["v"][0], int(q["i"][0])), "application/octet-stream")
        if u.path == "/models/mediapipe/holistic_landmarker.task":
            target = MODEL_PATH
        else:
            target = (ROOT / u.path.lstrip("/")).resolve()
            if not any(target.is_relative_to(r.resolve()) for r in STATIC_ROOTS) or not target.is_file():
                return self._send(404, b"not found", "text/plain")      # chỉ phục vụ đúng các thư mục cần thiết
        self._send(200, target.read_bytes(), MIME.get(target.suffix, "application/octet-stream"))

    def do_POST(self) -> None:  # noqa: N802
        if urlparse(self.path).path != "/api/result":
            return self._send(404, b"", "text/plain")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.results[(body["video"], body["delegate"])] = body
        self._send(200, b"{}", "application/json")


def run_web(videos: list[Video], delegates: list[str], headed: bool, channel: str) -> ParityServer:
    srv = ParityServer(videos)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/frontend/parity/index.html?delegates={','.join(delegates)}"
    cmd = ["node", str(FRONTEND / "parity" / "run_web.mjs"), url, "--channel", channel] + (["--headed"] if headed else [])
    code = subprocess.call(cmd, cwd=FRONTEND)
    srv.shutdown()
    if code != 0:
        raise SystemExit(f"trang kiểm thử lỗi (mã {code})")
    return srv


# ---- so sánh keypoint --------------------------------------------------------------------------------------

def web_raw(result: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Bản tin trình duyệt -> RAW (T, 1605) qua đúng đường đi của backend; kiểm tra khối thiếu."""
    rows, invalid, block_ok, block_total = [], 0, 0, 0
    sliced = {"pose": set(), "face": set()}
    for msg, counts in zip(result["frames"], result["counts"]):
        try:
            raw = join_raw(KeypointMessage.model_validate(msg).to_parts())
        except ValidationError:
            invalid += 1
            raw = np.zeros(L.RAW_DIM, dtype=np.float32)
        for name, (sl, _) in BLOCKS.items():
            detected = counts[name] > 0
            # MediaPipe trả rỗng <=> bản tin null <=> khối RAW toàn 0
            block_ok += (detected == (msg[name] is not None) == bool(np.any(raw[sl] != 0)))
            block_total += 1
        for name in sliced:
            if counts[name]:
                sliced[name].add(counts[name])
        rows.append(raw)
    info = {"invalid_messages": invalid, "missing_block_ok": block_ok / max(block_total, 1),
            "web_points_before_cut": {k: sorted(v) for k, v in sliced.items()}}
    return np.stack(rows), info


def _present(raw: np.ndarray, sl: slice) -> np.ndarray:
    return np.any(raw[:, sl] != 0, axis=1)


def _shoulder_width(raw: np.ndarray, aspect: float) -> np.ndarray:
    pose = raw[:, L.RAW_POSE].reshape(len(raw), L.POSE_UPPER_N, 3)
    d = (pose[:, L.LEFT_SHOULDER, :2] - pose[:, L.RIGHT_SHOULDER, :2]) * np.array([aspect, 1.0])
    return np.linalg.norm(d, axis=1)


def compare_keypoints(py: np.ndarray, web: np.ndarray, aspect: float) -> dict[str, Any]:
    fp, vp = normalize_raw_sequence(py, aspect)
    fw, vw = normalize_raw_sequence(web, aspect)
    out: dict[str, Any] = {"frames": len(py), "valid_py": int(vp.sum()), "valid_web": int(vw.sum()), "blocks": {}}
    sw = _shoulder_width(py, aspect)
    for name, (fsl, n) in FEAT_BLOCKS.items():
        rsl, rn = BLOCKS[name]
        both = vp & vw & _present(py, rsl) & _present(web, rsl)
        blk: dict[str, Any] = {"frames_compared": int(both.sum())}
        if both.any():
            d = fp[both][:, fsl].reshape(-1, n, 3) - fw[both][:, fsl].reshape(-1, n, 3)
            e3, e2 = np.linalg.norm(d, axis=2), np.linalg.norm(d[..., :2], axis=2)
            blk.update(mean=float(e3.mean()), p95=float(np.percentile(e3, 95)), mean_xy=float(e2.mean()),
                       p95_xy=float(np.percentile(e2, 95)), max=float(e3.max()))
            # thứ tự điểm: trên TOÀN BỘ điểm RAW (mặt đủ 468), tọa độ ảnh / bề rộng vai, chỉ x, y
            ok = both & (sw > 1e-6)
            rp = py[ok][:, rsl].reshape(-1, rn, 3)[..., :2] * np.array([aspect, 1.0])
            rw = web[ok][:, rsl].reshape(-1, rn, 3)[..., :2] * np.array([aspect, 1.0])
            per_idx = (np.linalg.norm(rp - rw, axis=2) / sw[ok][:, None]).mean(axis=0)
            med = float(np.median(per_idx))
            blk.update(order_max_ratio=float(per_idx.max() / med) if med > 0 else 0.0,
                       order_worst_index=int(per_idx.argmax()), raw_mean=float(per_idx.mean()))
        out["blocks"][name] = blk
    # tay bị khuất: một bản thấy tay, bản kia không
    hp = np.stack([_present(py, L.RAW_LEFT), _present(py, L.RAW_RIGHT)], 1)
    hw = np.stack([_present(web, L.RAW_LEFT), _present(web, L.RAW_RIGHT)], 1)
    out["occlusion_mismatch"] = float(np.mean(np.any(hp != hw, axis=1)))
    # chẩn đoán: lệch ở phía nào, có nằm sát lúc tay xuất hiện/biến mất (±3 frame) trong bản Python không
    mism = hp != hw
    trans = np.zeros_like(hp)
    trans[1:] = hp[1:] != hp[:-1]
    near = np.zeros_like(hp)
    for k in range(-3, 4):
        near |= np.roll(trans, k, axis=0)
    out["occlusion_detail"] = {"py_only": int((hp & ~hw).sum()), "web_only": int((~hp & hw).sum()),
                               "near_transition": int((mism & near).sum()), "total": int(mism.sum())}
    out["hands_py"] = hp.mean(0).round(3).tolist()
    out["hands_web"] = hw.mean(0).round(3).tolist()
    # trái/phải: mỗi tay của bản web phải gần tay CÙNG BÊN của bản Python hơn tay bên kia
    correct = wrong = 0
    hands = (L.RAW_LEFT, L.RAW_RIGHT)

    def dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm((a.reshape(21, 3)[:, :2] - b.reshape(21, 3)[:, :2]) * [aspect, 1.0], axis=1).mean())

    for t in range(len(py)):
        for s in (0, 1):
            if not hw[t, s]:
                continue
            same = dist(web[t, hands[s]], py[t, hands[s]]) if hp[t, s] else None
            opp = dist(web[t, hands[s]], py[t, hands[1 - s]]) if hp[t, 1 - s] else None
            if same is not None and (opp is None or same <= opp):
                correct += 1
            elif opp is not None and (same is None or opp < same) and opp < 0.3 * max(sw[t], 1e-6):
                wrong += 1                      # web gắn nhãn tay này ngược với Python
    out["lr_checked"] = correct + wrong
    out["lr_match"] = correct / (correct + wrong) if correct + wrong else 1.0
    return out


# ---- so sánh gloss -------------------------------------------------------------------------------------------

def run_recognizer(predictor: Any, raw: np.ndarray, ts: list[int], aspect: float,
                   params: StreamParams | None) -> tuple[list[tuple[int, np.ndarray]], list[str]]:
    if params is None:      # dò từng cửa sổ: không cổng ổn định, không ngưỡng
        stride = (predictor.config.stream.stride_ms if predictor.config.stream else 167)
        params = StreamParams(stride_ms=stride, n_stable=1, threshold=0.0)
        rec = OnlineRecognizer(predictor, params, aspect=aspect)
        rec.window_log = []
    else:
        rec = OnlineRecognizer(predictor, params, aspect=aspect)
    emitted = []
    for frame, t in zip(raw, ts):
        p = rec.push(frame, t)
        if p is not None:
            emitted.append(p.gloss)
    return rec.window_log or [], emitted


def compare_glosses(bundle: Path, videos: list[Video], webs: dict[str, np.ndarray]) -> dict[str, Any]:
    predictor = load_bundle(bundle)
    agree = total = same_seq = 0
    per_video = {}
    for v in videos:
        wp, ep = run_recognizer(predictor, v.py_raw, v.ts, v.aspect, None)
        ww, ew = run_recognizer(predictor, webs[v.id], v.ts, v.aspect, None)
        a = sum(int(np.argmax(x[1]) == np.argmax(y[1])) for x, y in zip(wp, ww))
        agree, total = agree + a, total + len(wp)
        _, sp = run_recognizer(predictor, v.py_raw, v.ts, v.aspect, predictor.config.stream or StreamParams(
            stride_ms=167, n_stable=2, threshold=0.8))
        _, sw = run_recognizer(predictor, webs[v.id], v.ts, v.aspect, predictor.config.stream or StreamParams(
            stride_ms=167, n_stable=2, threshold=0.8))
        same_seq += sp == sw
        per_video[v.id] = {"windows": len(wp), "argmax_agree": a / max(len(wp), 1), "py": sp, "web": sw,
                           "label": v.gloss}
    return {"bundle": predictor.config.version, "argmax_agree": agree / max(total, 1), "windows": total,
            "n_videos": len(videos),
            "same_sequence": same_seq, "videos": per_video}


# ---- báo cáo -------------------------------------------------------------------------------------------------

def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(xs, q)) if xs else 0.0


def verdict(kp: dict[str, Any], gl: list[dict[str, Any]], miss_ok: float, invalid: int) -> dict[str, bool]:
    T = THRESHOLDS
    blocks = [b for b in kp["blocks"].values() if b["frames_compared"]]
    return {
        "mean": all(b["mean"] <= T["mean"] for b in blocks),
        "p95": all(b["p95"] <= T["p95"] for b in blocks),
        "order": all(b["order_max_ratio"] <= T["order_ratio"] for b in blocks),
        "lr": kp["lr_match"] >= T["lr"],
        "occlusion": kp["occlusion_mismatch"] <= T["occlusion"],
        "missing_block": miss_ok >= T["missing_block"] and invalid == 0,
        "argmax": all(g["argmax_agree"] >= T["argmax"] for g in gl),
        "sequence": all(g["same_sequence"] >= T["sequence"] * g["n_videos"] - 1e-9 for g in gl),
    }


def aggregate(per_video: dict[str, dict[str, Any]], videos: list[Video]) -> dict[str, Any]:
    """Gộp các video: trung bình có trọng số theo số frame được so."""
    out: dict[str, Any] = {"blocks": {}}
    for name in BLOCKS:
        rows = [(per_video[v.id]["blocks"][name], per_video[v.id]["blocks"][name]["frames_compared"]) for v in videos]
        rows = [(b, n) for b, n in rows if n]
        if not rows:
            out["blocks"][name] = {"frames_compared": 0}
            continue
        n_all = sum(n for _, n in rows)
        out["blocks"][name] = {
            "frames_compared": n_all,
            **{k: sum(b[k] * n for b, n in rows) / n_all for k in ("mean", "mean_xy", "raw_mean")},
            **{k: max(b[k] for b, _ in rows) for k in ("p95", "p95_xy", "max", "order_max_ratio")},
        }
    frames = sum(len(v.ts) for v in videos)
    out["occlusion_mismatch"] = sum(per_video[v.id]["occlusion_mismatch"] * len(v.ts) for v in videos) / frames
    out["occlusion_detail"] = {k: sum(per_video[v.id]["occlusion_detail"][k] for v in videos)
                               for k in ("py_only", "web_only", "near_transition", "total")}
    checked = sum(per_video[v.id]["lr_checked"] for v in videos)
    out["lr_match"] = (sum(per_video[v.id]["lr_match"] * per_video[v.id]["lr_checked"] for v in videos) / checked
                       if checked else 1.0)
    out["lr_checked"] = checked
    return out


def fmt(x: float) -> str:
    return f"{x:.4f}"


def write_report(videos: list[Video], summary: dict[str, Any]) -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{videos[0].w}x{videos[0].h}"
    (REPORT_DIR / f"parity_{tag}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    T = THRESHOLDS
    md = [f"# GĐ4: kiểm tra so khớp MediaPipe web và Python ({tag})", "",
          "Sinh tự động bởi `python -m tools.mediapipe_parity`. Cách làm và ngưỡng: `docs/gd4_notes.md` §2.", "",
          f"- MediaPipe Python `{summary['versions']['mediapipe_py']}`, npm `@mediapipe/tasks-vision "
          f"{summary['versions']['tasks_vision']}`, cùng file `holistic_landmarker.task` "
          f"(crc32 `{summary['versions']['model_crc32']}`).",
          f"- Trình duyệt: {summary['env'].get('userAgent', '?')}",
          f"- WebGL: {summary['env'].get('webgl', '?')}",
          f"- Frame: hai bản nhận đúng cùng frame và mốc thời gian (crc32 lệch: {summary['crc_mismatch']} frame).",
          f"- {len(videos)} video, {sum(len(v.ts) for v in videos)} frame. Mô hình gloss đã huấn luyện trên chính các "
          "video này (bootstrap), nên phần so gloss chỉ kiểm tra *độ nhạy với khác biệt keypoint*, không phải độ chính xác.",
          ""]
    for d, r in summary["delegates"].items():
        if "error" in r:
            md += [f"## Bản web `{d}`: LỖI", "", f"`{r['error']}`", ""]
            continue
        a, vd = r["aggregate"], r["verdict"]
        ok = all(vd.values())
        md += [f"## Bản web `{d}`: {'ĐẠT' if ok else 'KHÔNG ĐẠT'}", "",
               "### Keypoint sau chuẩn hóa (đơn vị: bề rộng vai)", "",
               "| khối | frame so | TB 3D | p95 3D | TB x,y | p95 x,y | max | thứ tự: max/trung vị |",
               "|---|---|---|---|---|---|---|---|"]
        for name, b in a["blocks"].items():
            if not b["frames_compared"]:
                md.append(f"| {name} | 0 | – | – | – | – | – | – |")
                continue
            md.append(f"| {name} | {b['frames_compared']} | {fmt(b['mean'])} | {fmt(b['p95'])} | {fmt(b['mean_xy'])} | "
                      f"{fmt(b['p95_xy'])} | {fmt(b['max'])} | {b['order_max_ratio']:.2f} |")
        md += ["", "| tiêu chí | kết quả | ngưỡng | đạt |", "|---|---|---|---|",
               f"| sai số TB từng điểm (khối xấu nhất) | {max(b.get('mean', 0) for b in a['blocks'].values()):.4f} | "
               f"≤ {T['mean']} | {'✅' if vd['mean'] else '❌'} |",
               f"| sai số p95 (khối xấu nhất) | {max(b.get('p95', 0) for b in a['blocks'].values()):.4f} | ≤ {T['p95']} | "
               f"{'✅' if vd['p95'] else '❌'} |",
               f"| thứ tự điểm (max/trung vị theo chỉ số) | {max(b.get('order_max_ratio', 0) for b in a['blocks'].values()):.2f} | "
               f"≤ {T['order_ratio']} | {'✅' if vd['order'] else '❌'} |",
               f"| trái/phải khớp ({a['lr_checked']} lượt tay) | {a['lr_match']:.2%} | 100% | {'✅' if vd['lr'] else '❌'} |",
               f"| tay bị khuất lệch | {a['occlusion_mismatch']:.2%} | ≤ {T['occlusion']:.0%} | "
               f"{'✅' if vd['occlusion'] else '❌'} |",
               f"| khối thiếu → null → 0 | {r['missing_block_ok']:.2%}, bản tin lỗi: {r['invalid_messages']} | 100% | "
               f"{'✅' if vd['missing_block'] else '❌'} |"]
        for g in r["glosses"]:
            md.append(f"| cùng argmax từng cửa sổ (`{g['bundle']}`, {g['windows']} cửa sổ) | {g['argmax_agree']:.2%} | "
                      f"≥ {T['argmax']:.0%} | {'✅' if g['argmax_agree'] >= T['argmax'] else '❌'} |")
            md.append(f"| chuỗi gloss phát ra giống hệt (`{g['arch']}`) | {g['same_sequence']}/{len(videos)} | "
                      f"≥ {T['sequence']:.0%} | {'✅' if g['same_sequence'] >= T['sequence'] * len(videos) - 1e-9 else '❌'} |")
        od = a["occlusion_detail"]
        md += ["", f"Tay khuất lệch: {od['total']} lượt tay; chỉ Python thấy {od['py_only']}, chỉ web thấy "
               f"{od['web_only']}; nằm trong ±3 frame quanh lúc tay xuất hiện/biến mất (bản Python): "
               f"{od['near_transition']}/{od['total']}."]
        md += ["", f"Số điểm bản web trả trước khi cắt: {r['web_points_before_cut']} (cắt còn pose 25, mặt 468).", "",
               "### Theo video", "",
               "| gloss | loại | frame | TB tay trái | TB tay phải | TB mặt | tay khuất lệch | trái/phải | "
               + " | ".join(f"gloss {g['arch']} py → web" for g in r["glosses"]) + " |",
               "|---|---|---|---|---|---|---|---|" + "---|" * len(r["glosses"])]
        for v in videos:
            k = r["per_video"][v.id]
            cell = lambda n: fmt(k["blocks"][n]["mean"]) if k["blocks"][n]["frames_compared"] else "–"  # noqa: E731
            gl = " | ".join(f"{' '.join(g['videos'][v.id]['py']) or '∅'} → {' '.join(g['videos'][v.id]['web']) or '∅'}"
                            for g in r["glosses"])
            md.append(f"| {v.gloss} | {v.kind} | {len(v.ts)} | {cell('left_hand')} | {cell('right_hand')} | "
                      f"{cell('face')} | {k['occlusion_mismatch']:.1%} | {k['lr_match']:.0%} | {gl} |")
        md.append("")
    md += [f"## Thời gian MediaPipe mỗi frame (máy dev, frame {tag})", "",
           "| cách | p50 ms | p95 ms | FPS keypoint (1000 / TB) |", "|---|---|---|---|"]
    for name, t in summary["timing"].items():
        md.append(f"| {name} | {t['p50']:.1f} | {t['p95']:.1f} | {t['fps']:.1f} |")
    md += ["", "Đo trong bài so khớp: trình duyệt headless, frame lấy từ server cục bộ (không phải camera). "
           "FPS camera thật đo ở giao diện GĐ4 và đưa lên dashboard GĐ5.", ""]
    path = REPORT_DIR / f"parity_{tag}.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path


def timing(ms: list[float]) -> dict[str, float]:
    mean = float(np.mean(ms)) if ms else 0.0
    return {"p50": pct(ms, 50), "p95": pct(ms, 95), "mean": mean, "fps": 1000 / mean if mean else 0.0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--delegates", default="CPU,GPU")
    ap.add_argument("--headed", action="store_true", help="mở cửa sổ Chrome (mặc định headless)")
    ap.add_argument("--channel", default="chrome", help="chrome | msedge")
    ap.add_argument("--limit", type=int, default=None, help="chỉ chạy N video đầu (thử nhanh)")
    ap.add_argument("--scale", type=float, default=1.0, help="thu nhỏ frame cho cả hai bản, ví dụ 0.5 -> 640x360")
    args = ap.parse_args(argv)
    global SCALE
    SCALE = args.scale
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    configure_inference_threads()
    import mediapipe as mp

    vocab = load_vocab()
    videos = []
    for gloss, kind in VIDEOS[: args.limit]:
        e = vocab.find(gloss)
        path = REF_DIR / "videos" / e.qipedc.filename
        if not path.exists():
            raise SystemExit(f"thiếu video {path}: chạy python -m data_collection.download_references")
        videos.append(Video(e.qipedc.id, e.gloss, kind, path))
    ensure_model()

    print(f"[1/3] MediaPipe Python trên {len(videos)} video…")
    for v in videos:
        python_pass(v)
        print(f"  {v.gloss}: {len(v.ts)} frame, TB {np.mean(v.py_ms):.1f} ms/frame")

    delegates = [d.strip().upper() for d in args.delegates.split(",") if d.strip()]
    print(f"[2/3] MediaPipe web ({', '.join(delegates)}) trên Chrome…")
    srv = run_web(videos, delegates, args.headed, args.channel)

    print("[3/3] So sánh…")
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    from training.stress import latest_bundles

    pkg = json.loads((FRONTEND / "node_modules" / "@mediapipe" / "tasks-vision" / "package.json").read_text("utf-8"))
    summary: dict[str, Any] = {
        "versions": {"mediapipe_py": mp.__version__, "tasks_vision": pkg["version"],
                     "model_crc32": f"{zlib.crc32(MODEL_PATH.read_bytes()):08x}"},
        "videos": [{"id": v.id, "gloss": v.gloss, "kind": v.kind, "frames": len(v.ts), "fps": v.fps} for v in videos],
        "crc_mismatch": srv.crc_mismatch, "thresholds": THRESHOLDS, "delegates": {}, "env": {},
        "timing": {"python (CPU)": timing([x for v in videos for x in v.py_ms])},
    }
    for v in videos:
        np.save(DATA_OUT / f"{v.id}_{v.w}x{v.h}_python.npy", v.py_raw)
    for d in delegates:
        res = [srv.results.get((v.id, d)) for v in videos]
        if any(r is None or "error" in r for r in res):
            err = next((r.get("error", "") for r in res if r and "error" in r), "thiếu kết quả")
            summary["delegates"][d] = {"error": err}
            continue
        summary["env"] = res[0]["env"]
        webs, per_video, miss, invalid, cut = {}, {}, [], 0, {"pose": set(), "face": set()}
        for v, r in zip(videos, res):
            raw, info = web_raw(r)
            webs[v.id] = raw
            np.save(DATA_OUT / f"{v.id}_{v.w}x{v.h}_web_{d.lower()}.npy", raw)
            per_video[v.id] = compare_keypoints(v.py_raw, raw, v.aspect)
            miss.append(info["missing_block_ok"])
            invalid += info["invalid_messages"]
            for k in cut:
                cut[k].update(info["web_points_before_cut"][k])
        glosses = []
        for b in latest_bundles():
            g = compare_glosses(b, videos, webs)
            g["arch"] = json.loads((b / "bundle.json").read_text("utf-8"))["arch"]
            glosses.append(g)
        agg = aggregate(per_video, videos)
        summary["delegates"][d] = {
            "aggregate": agg, "per_video": per_video, "glosses": glosses, "missing_block_ok": float(np.mean(miss)),
            "invalid_messages": invalid, "web_points_before_cut": {k: sorted(s) for k, s in cut.items()},
            "verdict": verdict(agg, glosses, float(np.mean(miss)), invalid),
        }
        summary["timing"][f"web {d} (Chrome headless)"] = timing([x for r in res for x in r["times_ms"]])
    path = write_report(videos, summary)
    for d, r in summary["delegates"].items():
        print(f"  web {d}: " + ("LỖI " + r["error"] if "error" in r else
                                ("ĐẠT" if all(r["verdict"].values()) else "KHÔNG ĐẠT") + f" {r['verdict']}"))
    print(f"Báo cáo: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
