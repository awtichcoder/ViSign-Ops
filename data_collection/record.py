"""Quay dữ liệu ký hiệu qua webcam: đếm ngược -> quay một cửa sổ (mặc định 2.67 s) -> lưu keypoint .npy.

Ví dụ:
    python -m data_collection.record --signer S01 --gloss "vui mừng" --samples 40
    python -m data_collection.record --signer S01 --all            # lần lượt cả 30 từ
    python -m data_collection.record --signer S01 --all --missing  # chỉ từ còn thiếu mẫu

Phím tắt (cửa sổ webcam):
    SPACE  bắt đầu / tạm dừng quay liên tục
    R      xoá mẫu vừa lưu (ký sai)
    N / P  sang từ kế tiếp / từ trước
    V      xem video tham chiếu QIPEDC (miền Nam) của từ hiện tại
    Q, ESC thoát

Chỉ lưu keypoint, KHÔNG lưu video. Người ký phải được đăng ký đồng ý trước
(python -m data_collection.consent add --signer S01).

Dùng CHUNG pipeline với lúc chạy thật (backend/live): frame camera -> thu nhỏ về LIVE_WIDTH × LIVE_HEIGHT
(giữ tỉ lệ) -> JPEG chất lượng LIVE_JPEG_QUALITY -> gửi tối đa LIVE_MAX_FPS frame/giây -> ô chờ độ dài 1 -> MediaPipe
ở luồng riêng. Nhờ vậy dữ liệu huấn luyện có cùng độ nén, cùng FPS, cùng kiểu bỏ frame như khi dùng thật.
Với --source (video file), frame được đọc theo đúng thời gian thực để giả lập camera.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path

import cv2
import mediapipe as mp

from backend.config import get_settings
from backend.keypoints.validator import KeypointValidator
from backend.live.frames import FrameConfig, encode_jpeg, resize
from backend.live.pipeline import FrameResult, KeypointPipeline
from backend.keypoints.window import WINDOW_FRAMES, WINDOW_MS
from backend.validation_log import ValidationLogger
from backend.vocab import GlossEntry, load_vocab
from data_collection.attempts import log_attempt
from data_collection.consent import has_consent
from data_collection.download_references import DEFAULT_OUT as REF_DIR
from data_collection.draw import draw_parts, put_texts
from data_collection.recorder import QualityConfig, SampleRecorder, SampleResult
from data_collection.sample_io import DATA_RAW, SampleMeta, delete_sample, save_sample

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "validation_errors.jsonl"
WIN = "Thu du lieu VSL"

GREEN, RED, YELLOW, WHITE, GREY = (80, 200, 80), (60, 60, 230), (40, 200, 230), (255, 255, 255), (170, 170, 170)


class State(Enum):
    IDLE = auto()
    COUNTDOWN = auto()
    RECORDING = auto()
    RESULT = auto()


@dataclass
class Session:
    entries: list[GlossEntry]
    signer: str
    target: int
    out: Path
    idx: int = 0

    @property
    def entry(self) -> GlossEntry:
        return self.entries[self.idx]

    def count(self, entry: GlossEntry | None = None) -> int:
        e = entry or self.entry
        folder = self.out / "self" / e.slug
        return len(list(folder.glob(f"{self.signer}_*.npy"))) if folder.exists() else 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True, help="mã người ký đã đăng ký đồng ý (S01…)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gloss", action="append", help="gloss hoặc slug cần quay (lặp lại được)")
    g.add_argument("--all", action="store_true", help="quay lần lượt mọi gloss trong từ điển")
    ap.add_argument("--missing", action="store_true", help="bỏ qua gloss đã đủ số mẫu")
    ap.add_argument("--samples", type=int, default=40, help="số mẫu mục tiêu mỗi gloss cho người này")
    ap.add_argument("--seconds", type=float, default=WINDOW_MS / 1000,
                    help=f"thời lượng mỗi mẫu (mặc định = cửa sổ {WINDOW_FRAMES} frame @30 FPS)")
    ap.add_argument("--countdown", type=float, default=3.0, help="giây đếm ngược trước mẫu đầu")
    ap.add_argument("--gap", type=float, default=1.5, help="giây nghỉ giữa 2 mẫu liên tiếp")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--source", type=Path, help="dùng file video thay webcam (để kiểm thử)")
    ap.add_argument("--headless", action="store_true", help="không mở cửa sổ, tự chạy (kiểm thử với --source)")
    ap.add_argument("--out", type=Path, default=DATA_RAW)
    ap.add_argument("--skip-consent-check", action="store_true", help=argparse.SUPPRESS)  # chỉ cho test
    return ap.parse_args(argv)


def open_capture(args: argparse.Namespace) -> tuple[cv2.VideoCapture, float | None]:
    if args.source:
        cap = cv2.VideoCapture(str(args.source))
        return cap, cap.get(cv2.CAP_PROP_FPS) or 30.0
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY  # DSHOW mở nhanh hơn trên Windows
    cap = cv2.VideoCapture(args.camera, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    return cap, None


def play_reference(entry: GlossEntry) -> None:
    if entry.qipedc is None:
        print(f"{entry.gloss} (nhóm {entry.group}) không có video tham chiếu QIPEDC — xem docs/data_sources.md")
        return
    video = REF_DIR / "videos" / entry.qipedc.filename
    if not video.exists():
        print(f"Chưa có video tham chiếu {video.name} — chạy: python -m data_collection.download_references")
        return
    videos = [video]
    win = f"Video mau: {entry.slug}"
    for v in videos:
        cap = cv2.VideoCapture(str(v))
        while True:
            ok, f = cap.read()
            if not ok:
                break
            f = cv2.resize(f, (640, int(640 * f.shape[0] / f.shape[1])))
            put_texts(f, [(f"{entry.gloss}  ({v.stem})", (10, 10), 26, WHITE)])
            cv2.imshow(win, f)
            if cv2.waitKey(33) & 0xFF in (27, ord("q")):
                break
        cap.release()
    cv2.destroyWindow(win)


def live_frame_config() -> FrameConfig:
    s = get_settings()
    return FrameConfig(s.live_width, s.live_height, s.live_jpeg_quality, s.live_max_fps)


def send_size(w: int, h: int, cfg: FrameConfig) -> tuple[int, int]:
    """Giống targetSize() ở frontend/src/live/sender.js: rộng theo cấu hình, cao theo tỉ lệ camera."""
    width = min(cfg.width, w)
    return width, int(round(width * h / w / 2) * 2)


def build_meta(res: SampleResult, entry: GlossEntry, signer: str, w: int, h: int, duration_ms: int,
               pipeline: str | None = None) -> SampleMeta:
    return SampleMeta(
        source="self", gloss=entry.gloss, gloss_id=entry.id, slug=entry.slug, signer_id=signer,
        n_frames=res.n_frames, timestamps_ms=res.timestamps_ms, fps=round(max(res.fps, 0.01), 2),
        frame_width=w, frame_height=h, aspect=w / h,
        valid_frames=res.valid_frames, hands_detected=res.hands_detected,
        target_duration_ms=duration_ms, mediapipe_version=getattr(mp, "__version__", ""), frame_pipeline=pipeline,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.skip_consent_check and not has_consent(args.signer):
        print(f"LỖI: {args.signer} chưa đăng ký đồng ý. Chạy trước:\n"
              f"  python -m data_collection.consent add --signer {args.signer}")
        return 2

    vocab = load_vocab()
    try:
        entries = vocab.glosses if args.all else [vocab.find(g) for g in args.gloss]
    except KeyError as e:
        print(f"LỖI: {e}. Các gloss hợp lệ: {', '.join(vocab.labels)}")
        return 2
    sess = Session(entries=list(entries), signer=args.signer, target=args.samples, out=args.out)
    if args.missing:
        sess.entries = [e for e in sess.entries if sess.count(e) < args.samples]
        if not sess.entries:
            print("Mọi gloss đã đủ mẫu.")
            return 0

    cap, src_fps = open_capture(args)
    if not cap.isOpened():
        print("LỖI: không mở được camera/video. Thử --camera 1 hoặc kiểm tra quyền truy cập camera.")
        return 2

    logger = ValidationLogger(LOG_PATH, stage="keypoint", version="data_collection", min_interval_s=1.0)
    validator = KeypointValidator(logger)
    quality = QualityConfig()
    recorder = SampleRecorder(int(round(args.seconds * 1000)), validator, quality)
    state = State.COUNTDOWN if args.headless else State.IDLE
    t0 = time.monotonic()
    state_until = t0 + (0 if args.headless else args.countdown)
    saved: list[Path] = []
    last_msg: tuple[str, tuple[int, int, int]] = ("", WHITE)
    frame_idx = 0
    fps_ema = 0.0

    cfg = live_frame_config()
    pipe_label = f"live:{cfg.label}@{cfg.max_fps:g}fps"
    results: queue.Queue[FrameResult] = queue.Queue()
    pipeline = KeypointPipeline(results.put).start()
    last_parts = None
    last_sent_ts = -10**9
    rec_start_ts = 0
    proc_w = proc_h = 0

    print(f"Người ký {args.signer} — {len(sess.entries)} gloss, mục tiêu {args.samples} mẫu/gloss. Pipeline {pipe_label}.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if args.source:
                    break
                print("LỖI: mất tín hiệu camera.")
                break
            if src_fps:      # video file: đọc theo thời gian thực như camera
                time.sleep(max(0.0, t0 + frame_idx / src_fps - time.monotonic()))
            now = time.monotonic()
            ts = int(frame_idx * 1000 / src_fps) if src_fps else int((now - t0) * 1000)
            frame_idx += 1
            h, w = frame.shape[:2]
            # ---- cùng pipeline với live: giới hạn FPS -> thu nhỏ -> JPEG -> ô chờ 1 frame -> MediaPipe -----
            if ts - last_sent_ts >= 1000 / cfg.max_fps - 2:
                sw, sh = send_size(w, h, cfg)
                pipeline.submit(encode_jpeg(resize(frame, sw, sh), cfg.jpeg_quality or 90), ts)   # frame CHƯA lật
                last_sent_ts = ts
            fps_ema = pipeline.snapshot()["fps_processed"]
            new_results: list[FrameResult] = []
            while True:
                try:
                    new_results.append(results.get_nowait())
                except queue.Empty:
                    break
            if new_results:
                last_parts = new_results[-1].parts
                proc_w, proc_h = new_results[-1].width, new_results[-1].height

            # ---- máy trạng thái ------------------------------------------------
            if state == State.COUNTDOWN and now >= state_until:
                state = State.RECORDING
                recorder.reset()
                rec_start_ts = ts
            finished = False
            if state == State.RECORDING:
                for r in new_results:
                    if r.ts_ms >= rec_start_ts and recorder.add(r.parts, r.ts_ms, r.width / r.height):
                        finished = True
                        break
            if finished:
                res = recorder.finish()
                if not args.source:   # chỉ buổi quay webcam thật; kiểm thử bằng file video không ghi
                    log_attempt(res, args.signer, sess.entry.gloss, quality)   # cả lượt bị loại
                if res.accepted:
                    path = save_sample(res.raw, build_meta(res, sess.entry, args.signer, proc_w, proc_h,
                                                           recorder.duration_ms, pipe_label), args.out)
                    saved.append(path)
                    last_msg = (f"✓ Đã lưu mẫu {sess.count()}/{sess.target}  ({res.fps:.0f} FPS)", GREEN)
                else:
                    last_msg = ("✗ Quay lại: " + "; ".join(res.problems), RED)
                print(last_msg[0])
                state, state_until = State.RESULT, now + (0 if args.headless else args.gap)
            if state == State.RESULT and now >= state_until:
                if sess.count() >= sess.target:
                    if sess.idx + 1 >= len(sess.entries):
                        print("Hoàn thành mọi gloss.")
                        break
                    sess.idx += 1
                    state = State.COUNTDOWN if args.headless else State.IDLE
                    last_msg = (f"Xong. Tiếp theo: {sess.entry.gloss} — bấm SPACE", YELLOW)
                else:
                    state = State.COUNTDOWN
                state_until = now

            if args.headless:
                continue

            # ---- hiển thị (ảnh lật như gương, keypoint lật theo) ---------------
            view = cv2.flip(frame, 1)
            parts = last_parts
            if parts is not None:
                draw_parts(view, parts, mirror=True)
            texts = [
                (f"{sess.entry.gloss}", (12, 8), 40, WHITE),
                (f"{args.signer} · mẫu {sess.count()}/{sess.target} · từ {sess.idx + 1}/{len(sess.entries)}"
                 f" · {fps_ema:.0f} FPS", (12, 60), 20, GREY),
            ]
            if state == State.IDLE:
                texts.append(("SPACE: bắt đầu  V: video mẫu  N/P: đổi từ  R: xoá mẫu cuối  Q: thoát",
                              (12, h - 36), 18, WHITE))
            elif state == State.COUNTDOWN:
                left = max(0.0, state_until - now)
                texts.append((f"{left:.0f}" if left >= 0.5 else "Ký!", (w // 2 - 30, h // 2 - 50), 90, YELLOW))
            elif state == State.RECORDING:
                cv2.circle(view, (w - 30, 30), 12, RED, -1)
                texts.append((f"Đang quay {recorder.elapsed_ms / 1000:.1f}/{args.seconds:.1f} s", (w - 250, 18), 22, RED))
                bar = int((w - 24) * min(1.0, recorder.elapsed_ms / recorder.duration_ms))
                cv2.rectangle(view, (12, h - 10), (12 + bar, h - 4), RED, -1)
            hands = 0 if parts is None else (parts.left_hand is not None) + (parts.right_hand is not None)
            if parts is None or parts.pose is None:
                texts.append(("Không thấy người — lùi lại / bật đèn", (12, 95), 20, RED))
            elif hands == 0:
                texts.append(("Không thấy tay", (12, 95), 20, YELLOW))
            if last_msg[0]:
                texts.append((last_msg[0], (12, h - 72), 20, last_msg[1]))
            put_texts(view, texts)
            cv2.imshow(WIN, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord(" "):
                if state == State.IDLE:
                    state, state_until = State.COUNTDOWN, now + args.countdown
                    last_msg = ("", WHITE)
                else:
                    state, last_msg = State.IDLE, ("Tạm dừng — SPACE để tiếp tục", YELLOW)
                    recorder.reset()
            elif key == ord("r") and saved:
                delete_sample(saved.pop())
                last_msg = (f"Đã xoá mẫu vừa quay — còn {sess.count()}/{sess.target}", YELLOW)
            elif key in (ord("n"), ord("p")) and state in (State.IDLE, State.RESULT):
                step = 1 if key == ord("n") else -1
                sess.idx = (sess.idx + step) % len(sess.entries)
                state, last_msg = State.IDLE, ("", WHITE)
            elif key == ord("v") and state == State.IDLE:
                play_reference(sess.entry)

    finally:
        pipeline.stop()
    cap.release()
    cv2.destroyAllWindows()
    s = validator.stats
    print(f"Đã lưu {len(saved)} mẫu. Frame bị loại: {s.rejected}/{s.total} ({s.reject_rate:.1%}) "
          f"{s.rejected_by_reason or ''}. Log lỗi: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
