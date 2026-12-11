"""GĐ5: kịch bản bơm lỗi để kích hoạt từng cảnh báo và đo thời gian từ lúc lỗi xuất hiện đến lúc cảnh báo bật.

    python -m tools.alert_drills                     # mọi kịch bản, 1 lần
    python -m tools.alert_drills --repeat 3          # mỗi kịch bản 3 lần (số liệu cho thí nghiệm C)
    python -m tools.alert_drills --only gloss_repeat --only fallback_streak

Mỗi kịch bản chạy một máy chủ live THẬT (uvicorn, 127.0.0.1, cổng ngẫu nhiên) và một "camera giả" gửi frame JPEG
qua WebSocket như trình duyệt (8 byte mốc + JPEG, 15 FPS, gửi client_stats mỗi giây với độ trễ đầu-cuối tự đo, bấm
"kết thúc câu" sau mỗi 2 gloss). Để biết CHÍNH XÁC lúc lỗi xuất hiện:
- MediaPipe giả (độ trễ điều khiển được) thay MediaPipe thật; frame là ảnh tổng hợp (không dùng video người thật);
- mô hình nhận dạng giả phát gloss theo kịch bản (bình thường: 6 gloss xoay vòng, ~1 gloss/giây);
- LLM là mock với kịch bản bơm lỗi (LLM_MOCK_FAULTS) đổi được lúc chạy.

Trình tự: chạy bình thường WARMUP_S giây (cảnh báo nào bật lúc này = báo động giả, được ghi lại) -> bơm lỗi tại t0 ->
chờ cảnh báo đích bật (tối đa TIMEOUT_S) -> ghi t_bật - t0. Quy tắc và ngưỡng lấy nguyên từ
backend/resources/monitoring.toml; riêng "token trong ngày" đặt ngưỡng = token đã dùng + 1500 để chạy được trong vài
giây (t0 = lúc tổng token vượt ngưỡng).

Kết quả: docs/gd5/alert_drills.md và .json. LLM luôn là mock (không tốn token).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import socket
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from backend.config import ROOT, Settings, get_settings
from backend.keypoints.normalize import RawParts
from backend.live.frames import encode_jpeg
from backend.recognition.bundle import StreamParams

OUT_DIR = ROOT / "docs" / "gd5"
FPS = 15.0
WARMUP_S = 8.0
TIMEOUT_S = 45.0
GLOSSES = ["bạn", "hiểu", "chúng tôi", "đi học", "mẹ", "sức khỏe"]


# ---- thành phần giả điều khiển được ----------------------------------------------------------------

class DrillExtractor:
    """MediaPipe giả: trả một người có tay phải đang chuyển động; `delay` (giây) đổi được lúc chạy."""

    delay = 0.03

    def process(self, frame_bgr: np.ndarray, ts: int) -> RawParts:
        time.sleep(DrillExtractor.delay)
        pose = np.zeros((25, 3), np.float32)
        pose[:, :2] = 0.5
        pose[11, :2], pose[12, :2], pose[0, :2] = (0.6, 0.55), (0.4, 0.55), (0.5, 0.35)
        hand = np.full((21, 3), 0.5, np.float32)
        hand[:, 0] += (ts % 1000) / 10000
        hand[:, 1] = np.linspace(0.6, 0.7, 21)
        return RawParts(pose=pose, face=None, left_hand=None, right_hand=hand)

    def close(self) -> None:
        pass


class ScriptedPredictor:
    """Mô hình giả. normal: mỗi gloss thắng 2 cửa sổ rồi 8 cửa sổ blank (~1 gloss/giây), xoay vòng 6 gloss.
    repeat: một gloss xen blank liên tục (nhận dạng kẹt, ~5 lần/giây)."""

    def __init__(self) -> None:
        self.labels = [*GLOSSES, "_blank"]
        self.blank_index = len(GLOSSES)
        self.config = SimpleNamespace(stream=StreamParams(stride_ms=100, n_stable=2, threshold=0.5),
                                      version="drill-scripted-v1")
        self.mode = "normal"
        self.calls = 0

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        self.calls += 1
        if self.mode == "repeat":
            k = 0 if self.calls % 4 < 2 else self.blank_index
        else:
            phase = self.calls % 10
            k = (self.calls // 10) % len(GLOSSES) if phase < 2 else self.blank_index
        p = np.full((1, len(self.labels)), 0.02, np.float32)
        p[0, k] = 0.9
        return p


@dataclass
class Faults:
    """Trạng thái lỗi dùng chung giữa camera giả và các thành phần giả."""

    uplink_lag_s: float = 0.0           # mạng trình duyệt -> backend chậm (frame tới muộn, mốc vẫn là lúc chụp)
    camera_fps: float = FPS


@dataclass
class Drill:
    rule: str
    fault: str                           # mô tả lỗi bơm vào
    inject: Callable[[Any], None]        # nhận ctx (SimpleNamespace) và bơm lỗi
    t0_from_daily: bool = False          # t0 = lúc token trong ngày vượt ngưỡng


def _inject_llm(faults: list[str], latency_ms: float = 0.0) -> Callable[[Any], None]:
    def f(ctx: Any) -> None:
        ctx.backend.faults, ctx.backend.calls, ctx.backend.latency_ms = faults, 0, latency_ms
    return f


def _set(**kw: Any) -> Callable[[Any], None]:
    def f(ctx: Any) -> None:
        for k, v in kw.items():
            if k == "mp_delay":
                DrillExtractor.delay = v
            elif k == "mode":
                ctx.predictor.mode = v
            else:
                setattr(ctx.faults, k, v)
    return f


DRILLS = [
    Drill("e2e_frame_latency", "MediaPipe giả chậm 1,6 s/frame", _set(mp_delay=1.6)),
    Drill("e2e_client_latency", "mạng trình duyệt -> backend trễ 1,6 s", _set(uplink_lag_s=1.6)),
    Drill("e2e_sentence_latency", "LLM mock trả lời sau 1,6 s", _inject_llm([], latency_ms=1600)),
    Drill("mediapipe_slow", "MediaPipe giả 80 ms/frame", _set(mp_delay=0.08)),
    Drill("frame_drop_rate", "camera giả gửi 60 FPS (bỏ giới hạn max_fps)", _set(camera_fps=60.0)),
    Drill("validation_error_repeat", "LLM mock luôn trả JSON hỏng (bad_json)", _inject_llm(["bad_json"])),
    Drill("retry_rate", "LLM mock sai lần đầu, đúng lần 2 (bad_json,ok)", _inject_llm(["bad_json", "ok"])),
    Drill("fallback_streak", "LLM mock lỗi HTTP 500 (api_error)", _inject_llm(["api_error"])),
    Drill("gloss_repeat", "mô hình giả kẹt ở một gloss", _set(mode="repeat")),
    Drill("daily_tokens", "ngưỡng = token đã dùng + 1500; câu bình thường tiếp tục", lambda ctx: None,
          t0_from_daily=True),
]


# ---- camera giả (client WebSocket) -----------------------------------------------------------------

def _frames(n: int = 4) -> list[bytes]:
    rng = np.random.default_rng(0)
    base = np.linspace(0, 255, 1280, dtype=np.float32)[None, :, None].repeat(720, 0).repeat(3, 2)
    return [encode_jpeg(np.clip(base + rng.normal(0, 8, base.shape), 0, 255).astype(np.uint8), 90) for _ in range(n)]


async def fake_camera(url: str, faults: Faults, stop: threading.Event, stats: dict[str, Any]) -> None:
    import websockets

    from backend.live.server import HEADER

    frames = _frames()
    e2e: list[float] = []
    sent = 0
    glosses = 0
    async with websockets.connect(url, max_size=2**22) as ws:
        await ws.recv()                                           # hello

        async def send_later(data: bytes, lag: float) -> None:
            await asyncio.sleep(lag)
            try:
                await ws.send(data)
            except websockets.exceptions.ConnectionClosed:
                pass                      # drill kết thúc khi frame còn "trên đường"

        async def sender() -> None:
            nonlocal sent
            t_next = time.perf_counter()
            last_stats = time.perf_counter()
            while not stop.is_set():
                now = time.perf_counter()
                data = HEADER.pack(now * 1000) + frames[sent % len(frames)]
                sent += 1
                if faults.uplink_lag_s > 0:
                    asyncio.create_task(send_later(data, faults.uplink_lag_s))
                else:
                    await ws.send(data)
                if now - last_stats >= 1.0:
                    last_stats = now
                    xs = sorted(e2e[-60:])
                    await ws.send(json.dumps({
                        "type": "client_stats", "fps_camera": faults.camera_fps, "fps_sent": faults.camera_fps,
                        "skipped": 0, "width": 1280, "height": 720,
                        "e2e_ms_p50": round(xs[(len(xs) - 1) // 2], 1) if xs else None,
                        "e2e_ms_p95": round(xs[min(len(xs) - 1, round(0.95 * (len(xs) - 1)))], 1) if xs else None}))
                t_next += 1.0 / faults.camera_fps
                await asyncio.sleep(max(0.0, t_next - time.perf_counter()))

        async def receiver() -> None:
            nonlocal glosses
            while not stop.is_set():
                try:
                    msg = json.loads(await asyncio.wait_for(ws.recv(), timeout=0.5))
                except TimeoutError:
                    continue
                if msg["type"] == "keypoints":
                    e2e.append(time.perf_counter() * 1000 - msg["ts"])
                elif msg["type"] == "gloss":
                    glosses += 1
                    if glosses % 2 == 0:
                        await ws.send(json.dumps({"type": "end_sentence"}))
                elif msg["type"] == "sentence":
                    stats["sentences"] = stats.get("sentences", 0) + 1

        await asyncio.gather(sender(), receiver())
    stats.update({"frames_sent": sent, "glosses": glosses})


# ---- một kịch bản ----------------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@dataclass
class DrillResult:
    rule: str
    fault: str
    fired: bool
    detect_s: float | None
    value: float | None
    detail: str
    false_positives: list[str] = field(default_factory=list)   # cảnh báo bật trong lúc chạy bình thường
    cascade: list[str] = field(default_factory=list)           # cảnh báo khác bật sau khi bơm lỗi
    sentences: int = 0
    frames_sent: int = 0


def run_drill(drill: Drill, settings: Settings, phoenix: bool) -> DrillResult:
    import uvicorn

    from backend.compose import SentenceComposer, TranslationCache
    from backend.live.server import create_app
    from backend.llm.client import LLMClient
    from backend.llm.mock import MockBackend
    from backend.observability.config import MonitoringConfig, load_monitoring_config
    from backend.observability.monitor import Monitor
    from backend.observability.tracing import Telemetry
    from backend.validation_log import ValidationLogger

    DrillExtractor.delay = 0.03
    faults = Faults()
    predictor = ScriptedPredictor()
    backend = MockBackend()
    with tempfile.TemporaryDirectory(prefix="visign_drill_") as tmp_s:
        tmp = Path(tmp_s)
        port = _free_port()
        s = settings.model_copy(update={
            "mock_llm": True, "live_port": port, "live_trace_path": tmp / "trace.jsonl",
            "live_keypoint_log_path": tmp / "kp.jsonl", "compose_log_path": tmp / "compose.jsonl",
            "otel_project": "visign-drills", "trace_frame_sample_every": 15})
        cfg_raw = load_monitoring_config(s.monitoring_config_path).model_dump()
        mon = Monitor(MonitoringConfig.model_validate(cfg_raw), alert_log=tmp / "alerts.jsonl",
                      state_path=tmp / "daily.json")
        daily_rule = next(r for r in mon.config.alerts if r.id == "daily_tokens")
        daily_rule.threshold = 10**12                       # tắt trong lúc khởi động; đặt lại khi bơm lỗi
        crossed: dict[str, float] = {}
        orig_add = mon.daily.add

        def add(tokens_in: int, tokens_out: int, cost: float) -> None:
            orig_add(tokens_in, tokens_out, cost)
            if "t" not in crossed and mon.daily.today_tokens() > daily_rule.threshold:
                crossed["t"] = time.monotonic()

        mon.daily.add = add                                 # type: ignore[method-assign]
        tel = Telemetry(settings=s, enabled=phoenix, otlp=phoenix, sample_every=15)
        comp = SentenceComposer(LLMClient(backend, s), s, cache=TranslationCache(0),
                                logger=ValidationLogger(tmp / "compose.jsonl", "compose"))
        app = create_app(s, predictor=predictor, composer=comp, extractor_factory=DrillExtractor,  # type: ignore[arg-type]
                         telemetry=tel, monitor=mon)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        srv_thread = threading.Thread(target=server.run, daemon=True)
        srv_thread.start()
        while not server.started:
            time.sleep(0.05)

        stop = threading.Event()
        cam_stats: dict[str, Any] = {}
        cam = threading.Thread(target=lambda: asyncio.run(fake_camera(f"ws://127.0.0.1:{port}/ws", faults, stop,
                                                                      cam_stats)), daemon=True)
        cam.start()
        time.sleep(WARMUP_S)
        false_pos = sorted({e["rule"] for e in mon.engine.events if e["state"] == "firing"})
        ctx = SimpleNamespace(backend=backend, predictor=predictor, faults=faults, monitor=mon)
        if drill.t0_from_daily:
            daily_rule.threshold = mon.daily.today_tokens() + 1500
        t0 = time.monotonic()
        drill.inject(ctx)
        hit = None
        while time.monotonic() - t0 < TIMEOUT_S:
            hit = next((e for e in mon.engine.events if e["rule"] == drill.rule and e["state"] == "firing"
                        and e["t_mono"] >= t0), None)
            if hit:
                break
            time.sleep(0.05)
        if drill.t0_from_daily and "t" in crossed:
            t0 = crossed["t"]
        time.sleep(1.0)                                     # để thấy các cảnh báo kéo theo
        cascade = sorted({e["rule"] for e in mon.engine.events if e["state"] == "firing" and e["t_mono"] >= t0
                          and e["rule"] != drill.rule})
        DrillExtractor.delay = 0.0                          # MediaPipe giả trả nhanh để phiên đóng ngay
        stop.set()
        cam.join(10)
        server.should_exit = True
        # chờ máy chủ tắt HẲN (phiên live đóng, luồng MediaPipe/ghép câu dừng) trước khi sang kịch bản sau:
        # phiên cũ còn chạy sẽ chiếm CPU và làm sai số đo của kịch bản kế tiếp
        srv_thread.join(30)
        if srv_thread.is_alive():
            raise RuntimeError(f"máy chủ của kịch bản {drill.rule} không tắt sau 30 s")
        tel.flush()
        tel.shutdown()
    return DrillResult(drill.rule, drill.fault, hit is not None,
                       round(hit["t_mono"] - t0, 2) if hit else None, hit["value"] if hit else None,
                       hit["detail"] if hit else "", false_pos, cascade, cam_stats.get("sentences", 0),
                       cam_stats.get("frames_sent", 0))


# ---- báo cáo ---------------------------------------------------------------------------------------

def report(results: list[DrillResult], repeat: int, phoenix: bool) -> tuple[str, dict[str, Any]]:
    from backend.observability.config import load_monitoring_config

    cfg = load_monitoring_config(get_settings().monitoring_config_path)
    md = ["# GĐ5: kịch bản bơm lỗi và thời gian phát hiện cảnh báo", "",
          f"Sinh tự động bởi `python -m tools.alert_drills --repeat {repeat}`. Máy chủ live thật (127.0.0.1), camera giả "
          f"{FPS:g} FPS qua WebSocket, MediaPipe giả, mô hình giả theo kịch bản, LLM mock. Chạy bình thường "
          f"{WARMUP_S:g} s rồi bơm lỗi; thời gian phát hiện = lúc cảnh báo bật - lúc bơm lỗi (riêng `daily_tokens`: "
          f"- lúc tổng token vượt ngưỡng). Trace {'gửi tới Phoenix (project `visign-drills`)' if phoenix else 'tắt'}.",
          "", "| quy tắc | ngưỡng | lỗi bơm vào | bật | thời gian phát hiện (s) | giá trị lúc bật | cảnh báo kéo theo |",
          "|---|---|---|---|---|---|---|"]
    by_rule: dict[str, list[DrillResult]] = {}
    for r in results:
        by_rule.setdefault(r.rule, []).append(r)
    summary = {}
    for rule, rs in by_rule.items():
        rr = cfg.rule(rule)
        thr = getattr(rr, "threshold", None) if hasattr(rr, "threshold") else f"n={getattr(rr, 'n', '?')}"
        times = [r.detect_s for r in rs if r.detect_s is not None]
        ok = sum(r.fired for r in rs)
        t = (f"{statistics.median(times):.2f} (min {min(times):.2f}, max {max(times):.2f})" if len(times) > 1
             else f"{times[0]:.2f}" if times else "–")
        val = rs[-1].value
        cas = sorted({c for r in rs for c in r.cascade})
        md.append(f"| `{rule}` | {thr} | {rs[0].fault} | {ok}/{len(rs)} | {t} | "
                  f"{'' if val is None else round(val, 3)} {rs[-1].detail} | {', '.join(cas) or '–'} |")
        summary[rule] = {"fired": ok, "runs": len(rs), "detect_s": times}
    fp = sorted({f"{r.rule}: {', '.join(r.false_positives)}" for r in results if r.false_positives})
    md += ["", "Báo động giả trong lúc chạy bình thường (trước khi bơm lỗi): "
           + ("; ".join(fp) if fp else "**không có**") + ".", "",
           "Thời gian phát hiện gồm: thời gian để lỗi biểu hiện thành số liệu (ví dụ 1 frame chậm 1,6 s), số mẫu tối "
           "thiểu của quy tắc (min_samples), nhịp đánh giá (quy tắc theo frame tối đa 4 lần/giây, mọi quy tắc mỗi giây "
           "theo nhịp `tick`) và, với quy tắc theo câu, thời gian để có câu kế tiếp (camera giả bấm \"kết thúc câu\" "
           "sau mỗi 2 gloss, ~2 s/câu)."]
    return "\n".join(md) + "\n", summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--only", action="append", default=None, help="chỉ chạy quy tắc này (lặp lại được)")
    ap.add_argument("--no-phoenix", action="store_true", help="không gửi trace tới Phoenix")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    from tools.phoenix_local import port_open

    settings = get_settings()
    phoenix = not args.no_phoenix and port_open(6006)
    drills = [d for d in DRILLS if not args.only or d.rule in args.only]
    results = []
    for i in range(args.repeat):
        for d in drills:
            r = run_drill(d, settings, phoenix)
            results.append(r)
            print(f"[{i + 1}/{args.repeat}] {d.rule}: {'BẬT sau ' + str(r.detect_s) + ' s' if r.fired else 'KHÔNG BẬT'}"
                  f"  kéo theo: {r.cascade or '-'}  báo động giả: {r.false_positives or '-'}", flush=True)
    md, summary = report(results, args.repeat, phoenix)
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.only:
        (args.out / "alert_drills.md").write_text(md, encoding="utf-8")
        (args.out / "alert_drills.json").write_text(json.dumps({
            "repeat": args.repeat, "warmup_s": WARMUP_S, "fps": FPS, "summary": summary,
            "runs": [r.__dict__ for r in results]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(md)
    return 0 if all(r.fired for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
