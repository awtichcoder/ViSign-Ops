"""Xem lại một mẫu .npy dưới dạng khung xương (kiểm tra chất lượng / làm hình cho báo cáo).

    python -m data_collection.preview data/raw/self/chao/S01_....npy          # phát trong cửa sổ
    python -m data_collection.preview <file.npy> --save docs/figures/chao.png  # lưu ảnh ghép 8 frame
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from backend.keypoints.normalize import split_raw
from data_collection.draw import draw_parts, put_texts
from data_collection.sample_io import load_sample


def render(raw_frame: np.ndarray, w: int, h: int, caption: str) -> np.ndarray:
    canvas = np.full((h, w, 3), 30, dtype=np.uint8)
    draw_parts(canvas, split_raw(raw_frame))
    put_texts(canvas, [(caption, (8, 6), 18, (230, 230, 230))])
    return canvas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("npy", type=Path)
    ap.add_argument("--save", type=Path, help="lưu ảnh ghép thay vì phát")
    ap.add_argument("--n", type=int, default=8, help="số frame trong ảnh ghép")
    args = ap.parse_args(argv)

    raw, meta = load_sample(args.npy)
    w = 360
    h = int(w / meta.aspect)
    if args.save:
        idx = np.linspace(0, len(raw) - 1, args.n).round().astype(int)
        tiles = [render(raw[i], w, h, f"{meta.gloss} · f{i} · {meta.timestamps_ms[i]}ms") for i in idx]
        cols = 4
        rows = [np.hstack(tiles[r * cols:(r + 1) * cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[r * cols:(r + 1) * cols])))
                for r in range((len(tiles) + cols - 1) // cols)]
        args.save.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(args.save.suffix or ".png", np.vstack(rows))
        if not ok:
            raise OSError("không mã hoá được ảnh")
        args.save.write_bytes(buf.tobytes())  # imencode + write_bytes: hỗ trợ đường dẫn Unicode trên Windows
        print(f"Đã lưu {args.save}")
        return 0

    delay = int(1000 / max(meta.fps, 1))
    while True:
        for i, fr in enumerate(raw):
            cv2.imshow("preview", render(fr, w * 2, h * 2, f"{meta.gloss} · {meta.signer_id} · {i + 1}/{len(raw)}"))
            if cv2.waitKey(delay) & 0xFF in (27, ord("q")):
                cv2.destroyAllWindows()
                return 0


if __name__ == "__main__":
    raise SystemExit(main())
