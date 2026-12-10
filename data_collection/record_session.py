"""Quay dữ liệu theo PHIÊN (buổi quay) cho một người ký: tập train ILY và tập TEST webcam.

    python -m data_collection.record_session --signer S01 --split train            # ILY 20 mẫu (train)
    python -m data_collection.record_session --signer S01 --split test             # ILY 5 + 30 từ VSL × 5 (test)
    python -m data_collection.record_session --signer S01 --split test --resume    # tiếp phiên đang dở
    python -m data_collection.record_session --check                               # kiểm tra test tách khỏi train

Mỗi phiên chỉ có MỘT split (train hoặc test), nên ILY được chia train/test theo buổi quay. Mẫu test lưu ở
data/raw/self_test/<slug>/ (split="test") và training.data.load_clips không bao giờ nạp chúng vào train.

Trong phiên:
- thứ tự các lượt được TRỘN ngẫu nhiên (seed lưu trong file phiên);
- trước mỗi lượt: V xem video mẫu QIPEDC (ILY: hiện mô tả hình tay, vì không có video VSL);
- SPACE: đếm ngược rồi quay 2,67 s qua ĐÚNG pipeline live (thu nhỏ 1280 -> JPEG 90 -> ô chờ 1 frame -> MediaPipe);
- sau khi quay: XEM LẠI khung xương vừa quay. ENTER/K giữ, R quay lại. Mẫu bị kiểm tra chất lượng loại thì quay lại;
- mỗi mẫu giữ lại được lưu ngay và ghi vào data/raw/sessions/<mã phiên>.json: thoát giữa chừng (Q) không mất gì,
  chạy lại với --resume để tiếp;
- cảnh báo khi MediaPipe p50 > 60 ms (máy đang ở trạng thái chậm, docs/gd4/README.md): cắm sạc, chế độ hiệu năng cao.
"""

from __future__ import annotations

import argparse
import queue
import sys
import time
from datetime import datetime
from enum import Enum, auto
from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from backend.vocab import GlossEntry, Vocabulary, load_vocab
from data_collection.sample_io import DATA_RAW, SampleMeta, Split, iter_samples, load_sample, save_sample

SESSIONS_DIR = "sessions"
DEFAULT_COUNTS: dict[str, tuple[int, int]] = {"train": (20, 0), "test": (5, 5)}   # (ILY, mỗi từ VSL)
MP_WARN_MS = 60.0
ILY_HINT = ["ILY (ASL \"I love you\") — không có video VSL tham chiếu",
            "Ngón cái, ngón trỏ, ngón út DUỖI; ngón giữa và áp út GẬP.",
            "Lòng bàn tay hướng ra trước, tay ngang vai."]


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gloss: str
    slug: str
    sample: str | None = None         # đường dẫn .npy (tương đối với thư mục dữ liệu) khi đã giữ mẫu
    attempts: int = 0
    mp_p50_ms: float | None = None    # MediaPipe p50 lúc quay mẫu được giữ


class SessionState(BaseModel):
    model_config = ConfigDict(extra="forbid")

    session_id: str
    signer: str
    split: Split
    seed: int
    created: str
    updated: str
    frame_pipeline: str
    jobs: list[Job]
    mp_slow_samples: int = 0          # số mẫu giữ lại khi MediaPipe p50 > ngưỡng
    notes: list[str] = Field(default_factory=list)

    @property
    def done(self) -> int:
        return sum(j.sample is not None for j in self.jobs)

    @property
    def finished(self) -> bool:
        return self.done == len(self.jobs)

    def next_index(self) -> int | None:
        return next((i for i, j in enumerate(self.jobs) if j.sample is None), None)

    def path(self, root: Path) -> Path:
        return root / SESSIONS_DIR / f"{self.session_id}.json"

    def save(self, root: Path) -> Path:
        self.updated = datetime.now().isoformat(timespec="seconds")
        p = self.path(root)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=1), encoding="utf-8")
        tmp.replace(p)                 # ghi nguyên tử: tắt máy giữa chừng không hỏng file phiên
        return p


def build_jobs(vocab: Vocabulary, n_ily: int, n_vsl: int, seed: int) -> list[Job]:
    """Danh sách lượt quay đã trộn. Tránh hai lượt liền nhau cùng một từ khi có thể."""
    items: list[GlossEntry] = []
    for e in vocab.glosses:
        items += [e] * (n_ily if e.group == "asl_extra" else n_vsl)
    rng = np.random.default_rng(seed)
    order = [items[i] for i in rng.permutation(len(items))]
    for i in range(1, len(order)):          # đổi chỗ đơn giản để không lặp liền
        if order[i].gloss == order[i - 1].gloss:
            for j in range(i + 1, len(order)):
                if order[j].gloss != order[i - 1].gloss and (j + 1 >= len(order) or order[j + 1].gloss != order[i].gloss):
                    order[i], order[j] = order[j], order[i]
                    break
    return [Job(gloss=e.gloss, slug=e.slug) for e in order]


def new_session(signer: str, split: Split, vocab: Vocabulary, n_ily: int, n_vsl: int, seed: int | None,
                frame_pipeline: str) -> SessionState:
    now = datetime.now()
    seed = int(now.strftime("%H%M%S%f")) % (2**31) if seed is None else seed
    return SessionState(
        session_id=f"{signer}-{split}-{now:%Y%m%d-%H%M%S}", signer=signer, split=split, seed=seed,
        created=now.isoformat(timespec="seconds"), updated=now.isoformat(timespec="seconds"),
        frame_pipeline=frame_pipeline, jobs=build_jobs(vocab, n_ily, n_vsl, seed),
    )


def list_sessions(root: Path, signer: str | None = None) -> list[SessionState]:
    folder = root / SESSIONS_DIR
    out = [SessionState.model_validate_json(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
    return [s for s in out if signer is None or s.signer == signer]


def find_resumable(root: Path, signer: str, split: Split) -> SessionState | None:
    """Phiên dở gần nhất. Mẫu đã bị xoá khỏi đĩa thì đánh dấu là chưa quay."""
    cands = [s for s in list_sessions(root, signer) if s.split == split and not s.finished]
    if not cands:
        return None
    sess = max(cands, key=lambda s: s.created)
    for j in sess.jobs:
        if j.sample is not None and not (root / j.sample).exists():
            j.sample = None
    return sess


def store_sample(sess: SessionState, job: Job, raw: np.ndarray, meta: SampleMeta, root: Path, mp_p50: float,
                 slow: bool) -> Path:
    """Lưu một mẫu đã duyệt với split + mã phiên, rồi ghi file phiên ngay (thoát giữa chừng không mất mẫu)."""
    if meta.signer_id != sess.signer or meta.gloss != job.gloss:
        raise ValueError(f"mẫu {meta.signer_id}/{meta.gloss} không khớp lượt {sess.signer}/{job.gloss}")
    meta = SampleMeta(**{**meta.model_dump(), "split": sess.split, "session_id": sess.session_id})
    npy = save_sample(raw, meta, root)
    job.sample = npy.relative_to(root).as_posix()
    job.mp_p50_ms = round(mp_p50, 1)
    sess.mp_slow_samples += int(slow)
    sess.save(root)
    return npy


def check_test_isolation(root: Path = DATA_RAW) -> list[str]:
    """Các vi phạm (rỗng = ổn): mẫu test nằm trong thư mục train hoặc ngược lại; một phiên có cả train và test;
    mẫu tự quay thiếu split/phiên lại nằm ở thư mục test."""
    problems: list[str] = []
    split_of_session: dict[str, set[str]] = {}
    for npy in iter_samples(root):
        folder = npy.parent.parent.name
        _, meta = load_sample(npy)
        is_test_folder = folder.endswith("_test")
        if meta.is_test != is_test_folder:
            problems.append(f"{npy.relative_to(root)}: split={meta.split} nhưng nằm ở thư mục {folder}")
        if meta.session_id:
            split_of_session.setdefault(meta.session_id, set()).add(meta.split or "train")
    for sid, splits in sorted(split_of_session.items()):
        if len(splits) > 1:
            problems.append(f"phiên {sid} có cả {', '.join(sorted(splits))}")
    return problems


# ---------------------------------------------------------------------------
# Giao diện quay (webcam)
# ---------------------------------------------------------------------------

class State(Enum):
    IDLE = auto()
    COUNTDOWN = auto()
    RECORDING = auto()
    REVIEW = auto()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", help="mã người ký đã đăng ký đồng ý (S01…)")
    ap.add_argument("--split", choices=("train", "test"))
    ap.add_argument("--resume", action="store_true", help="tiếp phiên dở gần nhất của người ký và split này")
    ap.add_argument("--ily", type=int, help="số mẫu ILY (mặc định train 20, test 5)")
    ap.add_argument("--vsl", type=int, help="số mẫu mỗi từ VSL (mặc định train 0, test 5)")
    ap.add_argument("--seed", type=int, help="seed trộn thứ tự (mặc định theo giờ, lưu trong file phiên)")
    ap.add_argument("--jpeg-quality", type=int, default=90, help="chất lượng JPEG như live (mặc định 90)")
    ap.add_argument("--mp-warn-ms", type=float, default=MP_WARN_MS)
    ap.add_argument("--seconds", type=float, default=None, help="thời lượng mỗi mẫu (mặc định 2,67 s = cửa sổ)")
    ap.add_argument("--countdown", type=float, default=2.0)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--source", type=Path, help="video thay webcam (kiểm thử)")
    ap.add_argument("--headless", action="store_true", help="không mở cửa sổ, tự giữ mọi mẫu đạt (kiểm thử)")
    ap.add_argument("--out", type=Path, default=DATA_RAW)
    ap.add_argument("--list", action="store_true", help="liệt kê các phiên")
    ap.add_argument("--check", action="store_true", help="kiểm tra mẫu test tách khỏi train rồi thoát")
    ap.add_argument("--skip-consent-check", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if not (args.list or args.check) and not (args.signer and args.split):
        ap.error("cần --signer và --split (hoặc --list / --check)")
    return args


def show_hint(lines: list[str], seconds: float = 6.0) -> None:
    import cv2

    from data_collection.draw import put_texts

    img = np.zeros((220, 900, 3), np.uint8)
    put_texts(img, [(t, (16, 16 + 52 * i), 30 if i == 0 else 24, (255, 255, 255)) for i, t in enumerate(lines)])
    cv2.imshow("Mo ta ky hieu", img)
    cv2.waitKey(int(seconds * 1000))
    cv2.destroyWindow("Mo ta ky hieu")


def main(argv: list[str] | None = None) -> int:   # noqa: C901 — vòng lặp giao diện
    args = parse_args(argv)
    if args.check:
        problems = check_test_isolation(args.out)
        print("Mẫu test tách khỏi train: OK" if not problems else "VI PHẠM:\n  " + "\n  ".join(problems))
        return 0 if not problems else 1
    if args.list:
        for s in list_sessions(args.out, args.signer):
            print(f"{s.session_id:32s} {s.split:5s} {s.done:3d}/{len(s.jobs)} mẫu  MediaPipe chậm: {s.mp_slow_samples}")
        return 0

    import cv2
    import mediapipe as mp  # noqa: F401  (nạp sớm để báo lỗi môi trường trước khi mở camera)

    from backend.config import get_settings
    from backend.keypoints.validator import KeypointValidator
    from backend.keypoints.window import WINDOW_MS
    from backend.live.frames import FrameConfig, encode_jpeg, resize
    from backend.live.pipeline import FrameResult, KeypointPipeline
    from backend.validation_log import ValidationLogger
    from data_collection.attempts import log_attempt
    from data_collection.consent import has_consent
    from data_collection.draw import draw_parts, put_texts
    from data_collection.record import LOG_PATH, build_meta, open_capture, play_reference, send_size
    from data_collection.recorder import QualityConfig, SampleRecorder
    if not args.skip_consent_check and not has_consent(args.signer):
        print(f"LỖI: {args.signer} chưa đăng ký đồng ý. Chạy: python -m data_collection.consent add --signer {args.signer}")
        return 2
    problems = check_test_isolation(args.out)
    if problems:
        print("LỖI: dữ liệu hiện có vi phạm tách test/train:\n  " + "\n  ".join(problems))
        return 2

    vocab = load_vocab()
    s = get_settings()
    cfg = FrameConfig(s.live_width, s.live_height, args.jpeg_quality, s.live_max_fps)
    pipe_label = f"live:{cfg.label}@{cfg.max_fps:g}fps"
    sess = find_resumable(args.out, args.signer, args.split) if args.resume else None
    if args.resume and sess is None:
        print("Không có phiên dở — tạo phiên mới.")
    if sess is None:
        n_ily, n_vsl = DEFAULT_COUNTS[args.split]
        sess = new_session(args.signer, args.split, vocab, args.ily if args.ily is not None else n_ily,
                           args.vsl if args.vsl is not None else n_vsl, args.seed, pipe_label)
    elif sess.frame_pipeline != pipe_label:
        sess.notes.append(f"{datetime.now():%Y-%m-%d %H:%M} tiếp phiên với pipeline {pipe_label}")
    sess.save(args.out)
    print(f"Phiên {sess.session_id}: {sess.done}/{len(sess.jobs)} mẫu ({args.split}). Pipeline {pipe_label}. "
          f"File phiên: {sess.path(args.out)}")

    cap, src_fps = open_capture(args)
    if not cap.isOpened():
        print("LỖI: không mở được camera/video.")
        return 2
    logger = ValidationLogger(LOG_PATH, stage="keypoint", version="record_session", min_interval_s=1.0)
    validator = KeypointValidator(logger)
    quality = QualityConfig()
    duration_ms = int(round((args.seconds or WINDOW_MS / 1000) * 1000))
    recorder = SampleRecorder(duration_ms, validator, quality)
    results: queue.Queue[FrameResult] = queue.Queue()
    pipeline = KeypointPipeline(results.put).start()

    WHITE, RED, GREEN, YELLOW, GREY = (255, 255, 255), (60, 60, 230), (80, 200, 80), (40, 200, 230), (170, 170, 170)
    state = State.COUNTDOWN if args.headless else State.IDLE
    t0 = time.monotonic()
    state_until = t0 + (0 if args.headless else args.countdown)
    idx = sess.next_index()
    msg: tuple[str, tuple[int, int, int]] = ("", WHITE)
    rec_parts: list[tuple[int, object]] = []
    pending = None             # (SampleResult, proc_w, proc_h) chờ duyệt
    review_t0 = 0.0
    frame_idx, last_sent_ts, rec_start_ts, proc_w, proc_h = 0, -10**9, 0, 0, 0
    last_parts = None
    last_warn = -1e9

    def keep(job: Job, entry: GlossEntry, mp_p50: float, slow: bool) -> None:
        res, pw, ph = pending  # type: ignore[misc]
        meta = build_meta(res, entry, args.signer, pw, ph, recorder.duration_ms, pipe_label)
        store_sample(sess, job, res.raw, meta, args.out, mp_p50, slow)
        print(f"✓ {sess.done}/{len(sess.jobs)}  {job.gloss}  (MediaPipe p50 {mp_p50:.0f} ms)")

    try:
        while idx is not None:
            job = sess.jobs[idx]
            entry = vocab.find(job.gloss)
            ok, frame = cap.read()
            if not ok:
                break
            if src_fps:
                time.sleep(max(0.0, t0 + frame_idx / src_fps - time.monotonic()))
            now = time.monotonic()
            ts = int(frame_idx * 1000 / src_fps) if src_fps else int((now - t0) * 1000)
            frame_idx += 1
            h, w = frame.shape[:2]
            if ts - last_sent_ts >= 1000 / cfg.max_fps - 2:
                sw, sh = send_size(w, h, cfg)
                pipeline.submit(encode_jpeg(resize(frame, sw, sh), cfg.jpeg_quality or 90), ts)
                last_sent_ts = ts
            snap = pipeline.snapshot()
            mp_p50 = snap.get("mediapipe_ms_p50") or 0.0
            slow = mp_p50 > args.mp_warn_ms
            if slow and now - last_warn > 30:
                print(f"⚠ MediaPipe p50 {mp_p50:.0f} ms > {args.mp_warn_ms:.0f} ms — máy đang chậm (cắm sạc, chế độ "
                      f"hiệu năng cao, đóng bớt ứng dụng); mẫu quay lúc này dễ bị loại vì FPS thấp")
                last_warn = now
            new: list[FrameResult] = []
            while True:
                try:
                    new.append(results.get_nowait())
                except queue.Empty:
                    break
            if new:
                last_parts = new[-1].parts
                proc_w, proc_h = new[-1].width, new[-1].height

            if state == State.COUNTDOWN and now >= state_until:
                state, rec_parts = State.RECORDING, []
                recorder.reset()
                rec_start_ts = ts
            if state == State.RECORDING:
                for r in new:
                    if r.ts_ms < rec_start_ts:
                        continue
                    rec_parts.append((r.ts_ms, r.parts))
                    if recorder.add(r.parts, r.ts_ms, r.width / r.height):
                        res = recorder.finish()
                        job.attempts += 1
                        if not args.source:
                            log_attempt(res, args.signer, job.gloss, quality)
                        if res.accepted:
                            pending, review_t0 = (res, proc_w, proc_h), now
                            state = State.REVIEW
                            msg = ("Xem lại: ENTER/K giữ mẫu, R quay lại", YELLOW)
                        else:
                            state, msg = State.IDLE, ("✗ Quay lại: " + "; ".join(res.problems), RED)
                            print(msg[0])
                        break
            if args.headless:     # kiểm thử: tự giữ mọi mẫu đạt, tự quay lại mẫu bị loại
                if state == State.REVIEW:
                    keep(job, entry, mp_p50, slow)
                    pending, idx, state, state_until = None, sess.next_index(), State.COUNTDOWN, now
                elif state == State.IDLE:
                    state, state_until = State.COUNTDOWN, now
                continue

            # ---- hiển thị -----------------------------------------------------------------------------------
            view = cv2.flip(frame, 1)
            if state == State.REVIEW and rec_parts:
                view = (view * 0.25).astype(np.uint8)
                span = max(1, rec_parts[-1][0] - rec_parts[0][0])
                t = rec_parts[0][0] + int((now - review_t0) * 1000) % span
                parts = next((p for tt, p in rec_parts if tt >= t), rec_parts[-1][1])
                draw_parts(view, parts, mirror=True)  # type: ignore[arg-type]
            elif last_parts is not None:
                draw_parts(view, last_parts, mirror=True)
            texts = [(f"{job.gloss}", (12, 8), 40, WHITE),
                     (f"{sess.signer} · {sess.split.upper()} · {sess.done}/{len(sess.jobs)} · lượt thử {job.attempts}"
                      f" · {snap.get('fps_processed', 0):.0f} FPS · MediaPipe p50 {mp_p50:.0f} ms", (12, 60), 20, GREY)]
            if slow:
                texts.append((f"⚠ MediaPipe chậm ({mp_p50:.0f} ms > {args.mp_warn_ms:.0f}): cắm sạc / chế độ hiệu năng cao",
                              (12, 90), 20, RED))
            if state == State.IDLE:
                texts.append(("SPACE: quay  V: xem mẫu  Q: thoát (lưu phiên)", (12, h - 36), 18, WHITE))
            elif state == State.COUNTDOWN:
                left = max(0.0, state_until - now)
                texts.append((f"{left:.0f}" if left >= 0.5 else "Ký!", (w // 2 - 30, h // 2 - 50), 90, YELLOW))
            elif state == State.RECORDING:
                cv2.circle(view, (w - 30, 30), 12, RED, -1)
                texts.append((f"Đang quay {recorder.elapsed_ms / 1000:.1f}/{duration_ms / 1000:.2f} s",
                              (w - 260, 18), 22, RED))
            elif state == State.REVIEW:
                texts.append(("XEM LẠI — ENTER/K: giữ   R: quay lại", (12, h - 36), 22, YELLOW))
            if msg[0]:
                texts.append((msg[0], (12, h - 72), 20, msg[1]))
            put_texts(view, texts)
            cv2.imshow("Quay theo phien", view)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if state == State.IDLE and key == ord(" "):
                state, state_until, msg = State.COUNTDOWN, now + args.countdown, ("", WHITE)
            elif state == State.IDLE and key == ord("v"):
                if entry.qipedc is None:
                    show_hint(ILY_HINT)
                else:
                    play_reference(entry)
            elif state == State.REVIEW and key in (13, ord("k")):
                keep(job, entry, mp_p50, slow)
                pending, idx, state = None, sess.next_index(), State.IDLE
                msg = (f"✓ Đã lưu {sess.done}/{len(sess.jobs)}" + ("" if idx is None else
                       f" — tiếp: {sess.jobs[idx].gloss}"), GREEN)
            elif state == State.REVIEW and key == ord("r"):
                pending, state, msg = None, State.IDLE, ("Đã bỏ mẫu — SPACE để quay lại", YELLOW)
    finally:
        pipeline.stop()
        cap.release()
        sess.save(args.out)
        if not args.headless:
            cv2.destroyAllWindows()
    v = validator.stats
    print(f"Phiên {sess.session_id}: {sess.done}/{len(sess.jobs)} mẫu"
          f"{' — XONG' if sess.finished else ' — chưa xong, chạy lại với --resume'}. "
          f"Mẫu quay khi MediaPipe chậm: {sess.mp_slow_samples}. Frame bị loại {v.rejected}/{v.total}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
