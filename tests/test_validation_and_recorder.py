from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.keypoints.normalize import RawParts
from backend.keypoints.validator import KeypointValidator
from backend.keypoints.window import WINDOW_MS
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


def test_recorder_records_by_duration_and_saves(tmp_path: Path) -> None:
    rec = SampleRecorder(duration_ms=1450)
    i = 0
    while not rec.add(make_parts(seed=i), i * 50, 4 / 3):   # 20 FPS
        i += 1
    res = rec.finish()
    assert res.accepted and res.raw.shape == (30, L.RAW_DIM) and abs(res.fps - 20) < 0.01
    e = load_vocab().find("vui mừng")
    meta = SampleMeta(source="self", gloss=e.gloss, gloss_id=e.id, slug=e.slug, signer_id="S01",
                      n_frames=res.n_frames, timestamps_ms=res.timestamps_ms, fps=res.fps, frame_width=640,
                      frame_height=480, aspect=4 / 3, valid_frames=res.valid_frames,
                      hands_detected=res.hands_detected, target_duration_ms=1450)
    npy = save_sample(res.raw, meta, tmp_path)
    assert npy.parent == tmp_path / "self" / "vui_mung"
    raw, meta2 = load_sample(npy)
    np.testing.assert_array_equal(raw, res.raw)
    assert meta2.gloss == "vui mừng" and meta2.duration_ms == 1450 and iter_samples(tmp_path) == [npy]


@pytest.mark.parametrize("step_ms", [33, 50, 66])   # ~30, 20, 15 FPS
def test_recorder_same_duration_any_fps(step_ms: int) -> None:
    rec = SampleRecorder()                            # mặc định = WINDOW_MS
    i = 0
    while not rec.add(make_parts(seed=i), i * step_ms, 1.0):
        i += 1
    res = rec.finish()
    span = res.timestamps_ms[-1] - res.timestamps_ms[0]
    assert WINDOW_MS <= span < WINDOW_MS + step_ms


def test_recorder_rejects_sample_without_hands() -> None:
    rec = SampleRecorder(duration_ms=360)
    for i in range(10):
        rec.add(make_parts(seed=i, left=False, right=i < 3), i * 40, 1.0)
    res = rec.finish()
    assert not res.accepted and any("tay" in p for p in res.problems)


def _meta(**kw: object) -> SampleMeta:
    base: dict[str, object] = dict(source="self", gloss="chào", gloss_id=0, slug="chao", signer_id="S01", n_frames=3,
                                   timestamps_ms=[0, 1000, 2000], fps=1.0, frame_width=640, frame_height=480,
                                   aspect=4 / 3, valid_frames=[True] * 3, hands_detected=[1] * 3,
                                   target_duration_ms=2000)
    return SampleMeta(**{**base, **kw})


def test_sample_meta_time_checks() -> None:
    assert _meta().duration_ms == 2000
    with pytest.raises(ValidationError):
        _meta(timestamps_ms=[0, 1000, 1000])             # không tăng
    with pytest.raises(ValidationError):
        _meta(target_duration_ms=2667)                    # quay chưa đủ thời lượng
    with pytest.raises(ValidationError):
        _meta(target_duration_ms=None)                    # mẫu tự quay v2 phải ghi thời lượng
    assert _meta(source="qipedc", target_duration_ms=None).target_duration_ms is None


def test_vocab() -> None:
    v = load_vocab()
    assert len(v) == 31 and len(v.in_group("vsl")) == 30
    assert v.find("so_5").gloss == "năm"
    import unicodedata
    assert unicodedata.normalize("NFD", "vui mừng") in v  # gõ dấu kiểu NFD vẫn khớp
    assert "cảm ơn" not in v
    # chính sách: chỉ biến thể miền Nam (N) hoặc video duy nhất
    assert all(e.qipedc is not None and e.qipedc.id[-1] not in "BT" for e in v.in_group("vsl"))
    assert v.find("sáu").qipedc.region == "nam"
    assert v.with_qipedc == v.in_group("vsl")


def test_ily_is_asl_extra_not_vsl() -> None:
    """ILY là ký hiệu ASL: nhóm asl_extra, không có mã QIPEDC, không bị kiểm tra mã vùng miền từ chối."""
    from backend.vocab import GlossEntry

    v = load_vocab()
    ily = v.find("ily")
    assert ily.gloss == "ILY" and ily.group == "asl_extra" and ily.qipedc is None and ily.id == 30
    assert "ILY" in v and v.labels[:30] == [e.gloss for e in v.in_group("vsl")]   # id 30 VSL cũ giữ nguyên
    base = {"id": 0, "gloss": "x", "slug": "x", "category": "c"}
    with pytest.raises(ValidationError):
        GlossEntry(**base)                                     # VSL phải có video QIPEDC
    with pytest.raises(ValidationError):
        GlossEntry(**base, group="asl_extra", qipedc={"id": "W00489", "word": "chào", "region": "khong_ghi"})
    with pytest.raises(ValidationError):
        GlossEntry(**base, group="bsl")                         # nhóm lạ bị từ chối
    assert GlossEntry(**base, group="asl_extra").qipedc is None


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


def test_attempts_report_what_if(tmp_path: Path) -> None:
    from data_collection.attempts import load_attempts, log_attempt, report
    from data_collection.recorder import QualityConfig, SampleResult
    q = QualityConfig()
    for hands in ([1] * 10, [1] * 5 + [0] * 5, [1] * 3 + [0] * 7):   # 100%, 50%, 30% frame thấy tay
        res = SampleResult(raw=np.zeros((10, L.RAW_DIM), np.float32), timestamps_ms=list(range(0, 1000, 100)),
                           valid_frames=[True] * 10, hands_detected=hands, fps=10.0,
                           accepted=sum(h > 0 for h in hands) / 10 >= q.min_hand_ratio)
        log_attempt(res, "S01", "chào", q, tmp_path / "a.jsonl")
    rows = load_attempts(tmp_path / "a.jsonl")
    assert len(rows) == 3 and sum(not r["accepted"] for r in rows) == 1
    text = report(rows, q)
    assert "loại 1 (33.3%)" in text and "| 60% | 2 |" in text and "| 30% | 0 |" in text
