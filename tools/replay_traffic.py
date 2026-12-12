"""GĐ6: phát lại lưu lượng. Nhiều phiên giả chạy SONG SONG, mỗi phiên là một camera giả phát video QIPEDC qua
WebSocket giống trình duyệt, để canary có đủ mẫu.

    # máy chủ thật (MediaPipe thật), cho phép nhiều phiên:
    LIVE_MAX_SESSIONS=8 python -m backend.live
    python -m tools.replay_traffic --parallel 8 --duration 120

Mỗi phiên: chọn ngẫu nhiên (có seed) `--clips` video, phát liền nhau theo thời gian thật ở LIVE_MAX_FPS (frame thu
nhỏ + JPEG đúng cấu hình live, chuẩn bị sẵn trong bộ nhớ), bấm "kết thúc câu" sau mỗi 2 video, gửi client_stats mỗi
giây. Phiên ghi lại phiên bản được router gán (tin hello), gloss và câu nhận được; vì biết nhãn video nên tính được
độ đúng gloss theo phiên bản (chỉ dùng để đánh giá kịch bản, máy chủ không biết nhãn).

`KeypointCache` + `CachedExtractor`: chạy MediaPipe thật MỘT lần cho mọi frame phát lại (lưu ở logs/replay_cache/, không
commit), sau đó máy chủ trong kịch bản tra keypoint theo nội dung frame thay vì chạy MediaPipe. MediaPipe không thuộc
phiên bản (stable và canary dùng chung), còn 8 phiên MediaPipe song song sẽ chiếm hết CPU và làm nhiễu số đo độ trễ.
Video và keypoint chỉ nằm trên máy này.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import pickle
import random
import struct
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from backend.config import ROOT, Settings, get_settings
from backend.keypoints.normalize import RawParts
from backend.live.frames import FrameConfig, decode_jpeg, encode_jpeg, resize

HEADER = struct.Struct("<d")
CACHE_DIR = ROOT / "logs" / "replay_cache"
EMPTY = RawParts(None, None, None, None)


@dataclass
class Clip:
    gloss: str
    video_id: str
    frames: list[bytes]          # JPEG đúng cấu hình live, đã lấy mẫu theo FPS phát
    fps: float

    @property
    def seconds(self) -> float:
        return len(self.frames) / self.fps


def frame_config(s: Settings) -> FrameConfig:
    return FrameConfig(s.live_width, s.live_height, s.live_jpeg_quality, s.live_max_fps)


def load_clips(cfg: FrameConfig, glosses: list[str] | None = None) -> list[Clip]:
    """Video QIPEDC của từ điển -> frame JPEG phát ở cfg.max_fps (giống trình duyệt: lấy frame mới nhất mỗi nhịp)."""
    from backend.vocab import load_vocab
    from data_collection.download_references import DEFAULT_OUT as REF_DIR

    clips = []
    for e in load_vocab().with_qipedc:
        if glosses and e.gloss not in glosses:
            continue
        assert e.qipedc is not None
        path = Path(REF_DIR) / "videos" / e.qipedc.filename
        if not path.exists():
            continue
        cap = cv2.VideoCapture(str(path))
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames_in = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames_in.append(f)
        cap.release()
        n_out = int(len(frames_in) / fps_in * cfg.max_fps)
        out = []
        for k in range(n_out):
            img = frames_in[min(len(frames_in) - 1, int(round(k * fps_in / cfg.max_fps)))]
            out.append(encode_jpeg(resize(img, cfg.width, cfg.height), cfg.jpeg_quality or 95))
        if out:
            clips.append(Clip(e.gloss, e.qipedc.id, out, cfg.max_fps))
    if not clips:
        raise FileNotFoundError("không có video QIPEDC: chạy python -m data_collection.download_references")
    return clips


# ---- keypoint tra sẵn -----------------------------------------------------------------------------------------
def frame_key(frame_bgr: np.ndarray) -> bytes:
    return hashlib.blake2b(np.ascontiguousarray(frame_bgr[::4, ::4]).tobytes(), digest_size=16).digest()


@dataclass
class KeypointCache:
    table: dict[bytes, RawParts] = field(default_factory=dict)

    @classmethod
    def path_for(cls, cfg: FrameConfig) -> Path:
        return CACHE_DIR / f"keypoints_{cfg.label}@{cfg.max_fps:g}.pkl"

    @classmethod
    def load_or_build(cls, clips: list[Clip], cfg: FrameConfig, verbose: bool = True) -> "KeypointCache":
        path = cls.path_for(cfg)
        cache = cls()
        if path.exists():
            with path.open("rb") as f:
                cache.table = pickle.load(f)   # noqa: S301 (file do chính công cụ này tạo, trong logs/)
        missing = [c for c in clips if any(frame_key(decode_jpeg(b)) not in cache.table for b in c.frames[:1])]
        if missing:
            from data_collection.extractor import HolisticExtractor

            if verbose:
                print(f"  chạy MediaPipe một lần cho {len(missing)} video (lưu {path})")
            for c in missing:
                with HolisticExtractor() as ex:         # mỗi video một bộ trích (chế độ VIDEO, như một phiên mới)
                    for i, b in enumerate(c.frames):
                        img = decode_jpeg(b)
                        cache.table[frame_key(img)] = ex.process(img, int(i * 1000 / c.fps))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                pickle.dump(cache.table, f)
        return cache


class CachedExtractor:
    """Thay HolisticExtractor trong kịch bản: tra keypoint theo nội dung frame (frame lạ -> không thấy người)."""

    def __init__(self, cache: KeypointCache, delay_s: float = 0.0) -> None:
        self.cache, self.delay_s = cache, delay_s
        self.misses = 0

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> RawParts:
        if self.delay_s:
            time.sleep(self.delay_s)
        parts = self.cache.table.get(frame_key(frame_bgr))
        if parts is None:
            self.misses += 1
            return EMPTY
        return parts

    def close(self) -> None: ...


# ---- phiên giả ------------------------------------------------------------------------------------------------------
def lcs(a: list[str], b: list[str]) -> int:
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            dp[i + 1][j + 1] = dp[i][j] + 1 if x == y else max(dp[i][j + 1], dp[i + 1][j])
    return dp[-1][-1]


async def run_session(url: str, clips: list[Clip], per_sentence: int = 2, origin: str | None = None) -> dict[str, Any]:
    import websockets

    out: dict[str, Any] = {"expected": [c.gloss for c in clips], "glosses": [], "sentences": [], "frames_sent": 0}
    t_start = time.perf_counter()
    async with websockets.connect(url, max_size=2**22, origin=origin) as ws:   # type: ignore[arg-type]
        hello = json.loads(await ws.recv())
        if hello.get("type") != "hello":
            return {**out, "rejected": True, "message": hello.get("message")}
        out.update(session=hello.get("session"), release=hello.get("release"), version=hello.get("version"),
                   t_hello=time.monotonic())
        pending_sentences = 0

        async def receiver() -> None:
            nonlocal pending_sentences
            async for raw in ws:
                m = json.loads(raw)
                if m["type"] == "gloss":
                    out["glosses"].append(m["gloss"])
                elif m["type"] == "sentence":
                    out["sentences"].append({k: m.get(k) for k in ("source", "attempts", "schema_valid", "glosses")})
                    pending_sentences = max(0, pending_sentences - 1)

        recv_task = asyncio.create_task(receiver())
        try:
            t0 = time.perf_counter()
            k = 0
            last_stats = t0
            for i, clip in enumerate(clips):
                for frame in clip.frames:
                    target = t0 + k / clip.fps
                    delay = target - time.perf_counter()
                    if delay > 0:
                        await asyncio.sleep(delay)
                    now = time.perf_counter()
                    await ws.send(HEADER.pack((now - t0) * 1000) + frame)
                    k += 1
                    if now - last_stats >= 1.0:
                        last_stats = now
                        await ws.send(json.dumps({"type": "client_stats", "fps_camera": clip.fps,
                                                  "fps_sent": clip.fps}))
                if (i + 1) % per_sentence == 0 or i == len(clips) - 1:
                    await ws.send(json.dumps({"type": "end_sentence"}))
                    pending_sentences += 1
            out["frames_sent"] = k
            deadline = time.perf_counter() + 3.0          # chờ câu cuối
            while pending_sentences > 0 and time.perf_counter() < deadline:
                await asyncio.sleep(0.05)
        finally:
            recv_task.cancel()
    out["seconds"] = round(time.perf_counter() - t_start, 2)
    out["matched"] = lcs(out["expected"], out["glosses"])
    return out


async def run_traffic(url: str, clips: list[Clip], parallel: int, duration_s: float, clips_per_session: int = 8,
                      seed: int = 0, stop: asyncio.Event | None = None,
                      on_session: Any = None) -> list[dict[str, Any]]:
    """`parallel` phiên chạy liên tục (phiên xong thì mở phiên mới) tới khi hết giờ hoặc `stop` được đặt."""
    results: list[dict[str, Any]] = []
    deadline = time.perf_counter() + duration_s
    stop = stop or asyncio.Event()

    async def worker(w: int) -> None:
        rng = random.Random(seed * 1000 + w)
        await asyncio.sleep(w * 0.37)                       # không mở mọi phiên cùng lúc
        while time.perf_counter() < deadline and not stop.is_set():
            pick = [rng.choice(clips) for _ in range(clips_per_session)]
            try:
                r = await run_session(url, pick)
            except Exception as e:  # noqa: BLE001
                r = {"error": f"{type(e).__name__}: {e}"}
            r["worker"] = w
            results.append(r)
            if on_session is not None:
                on_session(r)
            if r.get("rejected"):
                await asyncio.sleep(0.5)

    await asyncio.gather(*(worker(w) for w in range(parallel)))
    return results


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("stable", "canary"):
        rs = [r for r in results if r.get("release") == name]
        exp = sum(len(r["expected"]) for r in rs)
        out[name] = {"sessions": len(rs), "sentences": sum(len(r["sentences"]) for r in rs),
                     "glosses": sum(len(r["glosses"]) for r in rs), "expected": exp,
                     "gloss_recall": round(sum(r["matched"] for r in rs) / exp, 3) if exp else None,
                     "gloss_precision": (round(sum(r["matched"] for r in rs) / g, 3)
                                         if (g := sum(len(r["glosses"]) for r in rs)) else None)}
    out["errors"] = sum(1 for r in results if "error" in r)
    out["rejected"] = sum(1 for r in results if r.get("rejected"))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=None, help="mặc định ws://127.0.0.1:LIVE_PORT/ws")
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--duration", type=float, default=120.0)
    ap.add_argument("--clips", type=int, default=8, help="số video mỗi phiên")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    s = get_settings()
    url = args.url or f"ws://127.0.0.1:{s.live_port}/ws"
    clips = load_clips(frame_config(s))
    print(f"{len(clips)} video, {args.parallel} phiên song song, {args.duration:g} s -> {url}")
    results = asyncio.run(run_traffic(url, clips, args.parallel, args.duration, args.clips, args.seed))
    print(json.dumps(summarize(results), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
