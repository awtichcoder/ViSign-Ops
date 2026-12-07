"""GĐ4: mức nền nhiễu, tiêu chí chọn cấu hình frame (không chạy MediaPipe)."""

from __future__ import annotations

import numpy as np

from tools.frame_variants import shift_image
from tools.live_configs import passes, passes_v1
from tools.noise_floor import error_structure


def test_shift_image_moves_one_pixel_without_black_border() -> None:
    img = np.zeros((4, 6, 3), np.uint8)
    img[:, 2] = 200
    out = shift_image(img, 1)
    assert out[0, 3, 0] == 200 and out[0, 2, 0] == 0 and out.shape == img.shape


def test_error_structure_separates_rigid_and_point_noise() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    rigid = rng.normal(0, 0.02, (n, 1, 3))
    point = rng.normal(0, 0.002, (n, 21, 3))
    s = error_structure((rigid + point).astype(np.float32))
    assert s["rigid_share"] > 0.9
    assert abs(s["rigid_std_xyz"][0] - 0.02) < 0.002 and abs(s["resid_std_xyz"][1] - 0.002) < 0.0005
    jump = np.zeros((10, 21, 3), np.float32)
    jump[:3] += 0.3                                         # 3/10 frame lệch cả bàn tay 0.3 × √3
    s = error_structure(jump)
    assert abs(s["jump_frames"] - 0.3) < 1e-9 and s["jump_rigid_norm_p50"] > 0.5


def _agg(p95: float, occl: float = 0.0) -> dict:
    blk = {"frames_compared": 10, "mean": 0.01, "p95": p95}
    return {"blocks": {"left_hand": blk, "right_hand": blk, "pose": {"frames_compared": 10, "mean": 0.01, "p95": 0.01},
                       "face": {"frames_compared": 0}}, "lr_match": 1.0, "occlusion_mismatch": occl}


def test_new_criteria_gloss_primary_and_keypoint_floor() -> None:
    good = [{"argmax_agree": 0.97, "same_sequence": 9, "n_videos": 10}]
    bad_seq = [{"argmax_agree": 0.99, "same_sequence": 8, "n_videos": 10}]
    assert all(passes(_agg(0.11), good, threshold=0.12).values())
    assert not passes(_agg(0.13), good, threshold=0.12)["keypoint_p95"]
    assert not passes(_agg(0.05), bad_seq, threshold=0.12)["sequence"]
    assert not passes_v1(_agg(0.11), good)["p95"]           # ngưỡng cũ 0.05 vẫn được ghi lại


def test_live_report_summarizes_last_session(tmp_path) -> None:  # noqa: ANN001
    import json

    from tools.live_report import main

    base = {"frames.received": 100, "frames.processed": 80, "frames.dropped": 20, "keypoint.total": 80,
            "keypoint.rejected": 4, "stage.mediapipe.ms_p50": 30.0, "stage.mediapipe.ms_p95": 45.0,
            "fps.processed": 9.5, "client.fps_camera": 30, "session.seconds": 12}
    rows = [{"ts": "t0", "span": "live_stats", "session.id": "old", **base},
            {"ts": "t1", "span": "live_stats", "session.id": "new", **base},
            {"ts": "t2", "span": "compose_sentence", "session.id": "new", "compose.source": "llm",
             "compose.latency_ms": 800, "sentence.end_reason": "pause", **base},
            {"ts": "t3", "span": "session_end", "session.id": "new", **base}]
    trace = tmp_path / "trace.jsonl"
    trace.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    out = tmp_path / "r.md"
    assert main(["--trace", str(trace), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert "`new`" in text and "`old`" not in text and "MediaPipe Holistic | 30.0 | 45.0" in text
    assert "(20%)" in text and "5.0%" in text and "pause ×1" in text
