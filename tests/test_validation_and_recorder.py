from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts
from backend.keypoints.validator import KeypointValidator
from backend.validation_log import ValidationLogger
from backend.vocab import QipedcRef, load_vocab
from data_collection.recorder import SampleRecorder
from data_collection.sample_io import SampleMeta, iter_samples, load_sample, save_sample
from tests.conftest import make_parts

REQUIRED = {"ts", "stage", "version", "attempt", "error_type", "field", "message", "raw_output", "suppressed"}


def read_log(path: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def test_validator_rejects_and_logs(tmp_path: Path) -> None:
    log = tmp_path / "v.jsonl"
    v = KeypointValidator(ValidationLogger(log, stage="keypoint", version="test"))
    assert v.check(make_parts(), 0) is not None
    p = make_parts()
    assert v.check(RawParts(None, None, p.left_hand, None), 33) is None          # không có người
    far = RawParts(p.pose, None, p.left_hand + np.float32(5.0), None)            # tay ở xa vô lý
    assert v.check(far, 66) is None
    assert v.stats.total == 3 and v.stats.accepted == 1
    rows = read_log(log)
    assert {r["error_type"] for r in rows} == {"no_pose", "value_error"}
    assert all(REQUIRED <= r.keys() for r in rows)
    assert rows[1]["field"] == "left_hand" and rows[1]["version"] == "test"
    assert "shoulders_xy" not in rows[0]["raw_output"]  # không log toạ độ đầy đủ


def test_logger_rate_limit_keeps_counts(tmp_path: Path) -> None:
    lg = ValidationLogger(tmp_path / "v.jsonl", stage="keypoint", min_interval_s=60)
    for _ in range(30):
        lg.log("no_pose", "pose", "x")
    assert lg.total == 30
    assert len(read_log(tmp_path / "v.jsonl")) == 1


def test_validation_disabled_lets_bad_frames_through() -> None:
    p = make_parts()
    v = KeypointValidator(enabled=False)
    f = v.check(RawParts(p.pose, None, p.left_hand + np.float32(5.0), None), 0)
    assert f is not None and max(abs(x) for x in f.left_hand) > L.COORD_LIMIT  # type: ignore[arg-type]
    assert v.check(RawParts(None, None, None, None), 1) is not None


def test_recorder_accepts_and_saves(tmp_path: Path) -> None:
    rec = SampleRecorder(n_frames=30)
    for i in range(30):
        done = rec.add(make_parts(seed=i), i * 50, 4 / 3)
    assert done
    res = rec.finish()
    assert res.accepted and res.raw.shape == (30, L.RAW_DIM) and abs(res.fps - 20) < 0.01
    e = load_vocab().find("vui mừng")
    meta = SampleMeta(source="self", gloss=e.gloss, gloss_id=e.id, slug=e.slug, signer_id="S01",
                      n_frames=30, timestamps_ms=res.timestamps_ms, fps=res.fps, frame_width=640,
                      frame_height=480, aspect=4 / 3, valid_frames=res.valid_frames,
                      hands_detected=res.hands_detected)
    npy = save_sample(res.raw, meta, tmp_path)
    assert npy.parent == tmp_path / "self" / "vui_mung"
    raw, meta2 = load_sample(npy)
    np.testing.assert_array_equal(raw, res.raw)
    assert meta2.gloss == "vui mừng" and iter_samples(tmp_path) == [npy]


def test_recorder_rejects_sample_without_hands() -> None:
    rec = SampleRecorder(n_frames=10)
    for i in range(10):
        rec.add(make_parts(seed=i, left=False, right=i < 3), i * 40, 1.0)
    res = rec.finish()
    assert not res.accepted and any("tay" in p for p in res.problems)


def test_vocab() -> None:
    v = load_vocab()
    assert len(v) == 30
    assert v.find("so_5").gloss == "năm"
    import unicodedata
    assert unicodedata.normalize("NFD", "vui mừng") in v  # gõ dấu kiểu NFD vẫn khớp
    assert "cảm ơn" not in v
    # chính sách: chỉ biến thể miền Nam (N) hoặc video duy nhất
    assert all(e.qipedc.id[-1] not in "BT" for e in v.glosses)
    assert v.find("sáu").qipedc.region == "nam"


@pytest.mark.parametrize("ref, ok", [
    ({"id": "W00570N", "word": "chị", "region": "nam"}, True),
    ({"id": "W00489", "word": "chào", "region": "khong_ghi"}, True),
    ({"id": "W00570B", "word": "chị", "region": "nam"}, False),       # Bắc
    ({"id": "W00570T", "word": "chị", "region": "khong_ghi"}, False),  # Trung
    ({"id": "W00570N", "word": "chị", "region": "khong_ghi"}, False),  # region sai hậu tố
    ({"id": "W00489", "word": "chào", "region": "nam"}, False),       # không ghi mà khai là Nam
    ({"id": "chao.mp4", "word": "chào", "region": "khong_ghi"}, False),
])
def test_qipedc_ref_southern_only(ref: dict[str, str], ok: bool) -> None:
    if ok:
        assert QipedcRef(**ref).video_url.endswith(f"/videos/{ref['id']}.mp4")
    else:
        with pytest.raises(ValidationError):
            QipedcRef(**ref)
