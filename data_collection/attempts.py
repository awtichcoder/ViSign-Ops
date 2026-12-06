"""Nhật ký mọi lượt quay (chấp nhận và bị loại) và báo cáo tỷ lệ loại theo ngưỡng.

record.py ghi mỗi lượt quay vào logs/recording_attempts.jsonl, chỉ gồm mã giả danh, gloss,
các tỷ lệ và lý do (không có keypoint). Báo cáo tính lại tỷ lệ loại cho nhiều ngưỡng "frame thấy tay"
trên cùng dữ liệu, để quyết định giữ hay chỉnh ngưỡng 40% mà không cần quay lại.

    python -m data_collection.attempts                     # mọi buổi quay
    python -m data_collection.attempts --signer S01 --md docs/recording_attempts.md
"""

from __future__ import annotations

import argparse
import json
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_collection.recorder import QualityConfig, SampleResult

ROOT = Path(__file__).resolve().parents[1]
ATTEMPTS_LOG = ROOT / "logs" / "recording_attempts.jsonl"
WHAT_IF_HAND = (0.3, 0.4, 0.5, 0.6)
_lock = threading.Lock()


def log_attempt(res: SampleResult, signer: str, gloss: str, quality: QualityConfig, path: Path = ATTEMPTS_LOG) -> None:
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "signer": signer, "gloss": gloss, "accepted": res.accepted,
        "valid_ratio": round(res.valid_ratio, 4), "hand_ratio": round(res.hand_ratio, 4), "fps": round(res.fps, 2),
        "n_frames": res.n_frames, "problems": res.problems,
        "thresholds": {"min_valid_ratio": quality.min_valid_ratio, "min_hand_ratio": quality.min_hand_ratio,
                       "min_fps": quality.min_fps},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_attempts(path: Path = ATTEMPTS_LOG, signer: str | None = None) -> list[dict[str, object]]:
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if signer is None or r["signer"] == signer]


def report(rows: list[dict[str, object]], quality: QualityConfig = QualityConfig()) -> str:
    if not rows:
        return "Chưa có lượt quay nào trong nhật ký."
    n = len(rows)
    rejected = [r for r in rows if not r["accepted"]]
    reasons: Counter[str] = Counter()
    for r in rejected:
        for p in r["problems"]:  # type: ignore[union-attr]
            reasons[str(p).split(" (")[0].split(" — ")[0]] += 1
    lines = [f"{n} lượt quay ({len({r['signer'] for r in rows})} người ký): chấp nhận {n - len(rejected)}, "
             f"**loại {len(rejected)} ({len(rejected) / n:.1%})**.", "", "Lý do loại (một lượt có thể nhiều lý do):", ""]
    lines += [f"- {k}: {v} ({v / n:.1%} số lượt)" for k, v in reasons.most_common()]

    def fails(r: dict[str, object], hand: float) -> bool:
        return (float(r["valid_ratio"]) < quality.min_valid_ratio or float(r["hand_ratio"]) < hand  # type: ignore[arg-type]
                or float(r["fps"]) < quality.min_fps)  # type: ignore[arg-type]

    lines += ["", "Nếu đổi ngưỡng \"frame thấy tay\" (giữ nguyên ngưỡng frame hợp lệ và FPS):", "",
              "| ngưỡng thấy tay | lượt bị loại | tỷ lệ loại | trong đó chỉ vì thiếu tay |", "|---|---|---|---|"]
    for h in sorted({*WHAT_IF_HAND, quality.min_hand_ratio}):
        f = [r for r in rows if fails(r, h)]
        only_hand = [r for r in f if not fails(r, 0.0)]
        mark = " ← đang dùng" if h == quality.min_hand_ratio else ""
        lines.append(f"| {h:.0%}{mark} | {len(f)} | {len(f) / n:.1%} | {len(only_hand)} |")
    hr = sorted(float(r["hand_ratio"]) for r in rows)  # type: ignore[arg-type]
    lines += ["", f"Phân bố tỷ lệ frame thấy tay: p5 {hr[int(0.05 * (n - 1))]:.0%}, p25 {hr[int(0.25 * (n - 1))]:.0%}, "
              f"trung vị {hr[(n - 1) // 2]:.0%}."]
    per_gloss = Counter(str(r["gloss"]) for r in rejected)
    if per_gloss:
        lines += ["", "Từ bị loại nhiều nhất: " + ", ".join(f"{g} ×{c}" for g, c in per_gloss.most_common(8))]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer")
    ap.add_argument("--log", type=Path, default=ATTEMPTS_LOG)
    ap.add_argument("--md", type=Path)
    args = ap.parse_args(argv)
    text = report(load_attempts(args.log, args.signer))
    print(text)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text("# Tỷ lệ mẫu bị loại khi quay\n\n" + text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
