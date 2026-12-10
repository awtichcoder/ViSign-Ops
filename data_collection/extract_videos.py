"""Trích keypoint từ video (QIPEDC hoặc video bất kỳ) -> .npy cùng định dạng.

Mặc định: xử lý mọi video tham chiếu trong từ điển đã tải bằng download_references.
Lưu TOÀN BỘ chuỗi frame theo fps gốc (độ dài thay đổi); GĐ2 sẽ lấy mẫu lại
theo thời gian về cửa sổ WINDOW_FRAMES (backend/keypoints/window.py).

    python -m data_collection.extract_videos
    python -m data_collection.extract_videos --video path/to/clip.mp4 --gloss "đồ ăn"
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from backend.keypoints.normalize import join_raw
from backend.keypoints.validator import KeypointValidator
from backend.validation_log import ValidationLogger
from backend.vocab import GlossEntry, load_vocab
from data_collection.download_references import DEFAULT_OUT as REF_DIR
from data_collection.extractor import HolisticExtractor
from data_collection.sample_io import DATA_RAW, SampleMeta, save_sample

ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = ROOT / "logs" / "validation_errors.jsonl"


def extract_video(path: Path, logger: ValidationLogger | None = None,
                  prep: Callable[[np.ndarray], np.ndarray] | None = None) -> tuple[np.ndarray, dict[str, object]]:
    """Video -> (raw (T, 1605), thông tin frame). Một landmarker mới cho mỗi video
    (chế độ VIDEO giữ trạng thái tracking giữa các frame liên tiếp).

    prep: biến đổi frame trước MediaPipe (ví dụ thu nhỏ + nén JPEG như live, xem data_collection.multi_vsl).
    w/h trả về là cỡ frame SAU prep (đúng cỡ MediaPipe nhìn thấy)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"không mở được {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    validator = KeypointValidator(logger)
    rows, ts_list, valid, hands = [], [], [], []
    w = h = 0
    with HolisticExtractor() as ex:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if prep is not None:
                frame = prep(frame)
            h, w = frame.shape[:2]
            ts = int(round(i * 1000 / fps))
            parts = ex.process(frame, ts)
            rows.append(join_raw(parts))
            ts_list.append(ts)
            valid.append(validator.check(parts, ts, w / h) is not None)
            hands.append((parts.left_hand is not None) + (parts.right_hand is not None))
            i += 1
    cap.release()
    if not rows:
        raise OSError(f"{path} không có frame nào")
    info = {"fps": fps, "w": w, "h": h, "timestamps_ms": ts_list, "valid": valid, "hands": hands}
    return np.stack(rows).astype(np.float32), info


def process(path: Path, entry: GlossEntry, out: Path, logger: ValidationLogger) -> Path:
    raw, info = extract_video(path, logger)
    meta = SampleMeta(
        source="qipedc", gloss=entry.gloss, gloss_id=entry.id, slug=entry.slug, signer_id="qipedc",
        n_frames=len(raw), timestamps_ms=info["timestamps_ms"], fps=float(info["fps"]),
        frame_width=int(info["w"]), frame_height=int(info["h"]), aspect=info["w"] / info["h"],
        valid_frames=info["valid"], hands_detected=info["hands"], origin_file=path.name,
        mediapipe_version=getattr(mp, "__version__", ""),
    )
    return save_sample(raw, meta, out, name=path.stem)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, help="1 video cụ thể (cần --gloss)")
    ap.add_argument("--gloss", help="gloss của --video")
    ap.add_argument("--videos-dir", type=Path, default=REF_DIR / "videos")
    ap.add_argument("--out", type=Path, default=DATA_RAW)
    ap.add_argument("--force", action="store_true", help="trích lại cả video đã xử lý")
    args = ap.parse_args(argv)

    vocab = load_vocab()
    logger = ValidationLogger(LOG_PATH, stage="keypoint", version="extract_videos", min_interval_s=1.0)
    if args.video:
        if not args.gloss:
            ap.error("--video cần kèm --gloss")
        jobs = [(args.video, vocab.find(args.gloss))]
    else:
        jobs = [(args.videos_dir / e.qipedc.filename, e) for e in vocab.with_qipedc]

    done = skipped = 0
    for path, entry in jobs:
        target = args.out / "qipedc" / entry.slug / f"{path.stem}.npy"
        if not path.exists():
            print(f"  ! thiếu {path.name} — chạy download_references trước")
            continue
        if target.exists() and not args.force:
            skipped += 1
            continue
        npy = process(path, entry, args.out, logger)
        raw = np.load(npy)
        print(f"  + {path.name:14s} {entry.gloss:10s} {raw.shape[0]:4d} frame -> {npy.relative_to(ROOT) if npy.is_relative_to(ROOT) else npy}")
        done += 1
    print(f"Xong: {done} video đã trích, {skipped} bỏ qua (đã có). Log lỗi: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
