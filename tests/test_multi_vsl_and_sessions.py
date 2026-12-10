"""Multi-VSL (cách chia của tác giả, ánh xạ nhãn, lọc 31 từ, đối chiếu vùng miền) và quay theo phiên (tách test/train).

Chỉ dùng dữ liệu giả: không cần video hay CSV thật của Multi-VSL."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.vocab import load_vocab
from data_collection import multi_vsl as mv
from data_collection import record_session as rs
from data_collection.sample_io import SampleMeta, load_sample, save_sample

# ---------------------------------------------------------------------------
# Multi-VSL
# ---------------------------------------------------------------------------


def _name(signer: int, label: int, view: str = "center", sep: str = "___", device: str = "02") -> str:
    return f"01_Ten_1-100_1-2-3_0108{sep}{view}_device{device}_signer{signer:02d}_{view}_ord1_{label}.mp4"


def test_official_split_is_authors_split() -> None:
    sp = mv.OFFICIAL_SPLIT
    assert sp["val"] == ("03", "08", "27", "31") and sp["test"] == ("04", "10", "12", "16", "21")
    assert len(sp["train"]) == 21 and "25" not in sp["train"] + sp["val"] + sp["test"]
    assert not set(sp["train"]) & set(sp["val"] + sp["test"])
    assert mv.official_split("04") == "test" and mv.official_split("01") == "train"
    with pytest.raises(ValueError):
        mv.official_split("25")


def test_parse_video_names() -> None:
    v = mv.MultiVslVideo.parse(_name(1, 61))
    assert (v.signer, v.view, v.label, v.split) == ("01", "center", 61, "train")
    v2 = mv.MultiVslVideo.parse(_name(3, 675, sep="_", device="02_2"))   # một "_" và thiết bị "02_2" đều có thật
    assert (v2.signer, v2.label, v2.split) == ("03", 675, "val")
    with pytest.raises(ValueError):
        mv.MultiVslVideo.parse(_name(1, 61), label=62)                    # nhãn CSV khác tên file
    with pytest.raises(ValueError):
        mv.MultiVslVideo.parse("video_khong_dung_mau.mp4")


def test_read_split_csv_checks_signer_split(tmp_path: Path) -> None:
    p = tmp_path / "test.csv"
    p.write_text("name,label,video_lb_id\n" + f"{_name(4, 7)},7,1\n{_name(10, 8)},8,2\n", encoding="utf-8")
    assert [v.label for v in mv.read_split_csv(p, "test")] == [7, 8]
    with pytest.raises(ValueError, match="thuộc tập test"):
        mv.read_split_csv(p, "train")


def test_label_map_json_csv_and_duplicates(tmp_path: Path) -> None:
    j = tmp_path / "label_map.json"
    j.write_text(json.dumps({"source": "giả", "received": "2026-12-11",
                             "labels": [{"label": 0, "gloss": " xin   chào "}, {"label": 1, "gloss": "bố"}]}),
                 encoding="utf-8")
    lm = mv.load_label_map(j)
    assert lm.gloss_of(0) == "xin chào" and lm.gloss_of(5) is None and str(lm.received) == "2026-12-11"
    c = tmp_path / "label_map.csv"
    c.write_text("label,gloss,region\n0,chào,Nam\n1,bố,\n", encoding="utf-8-sig")
    lc = mv.load_label_map(c)
    assert lc.labels[0].region == "Nam" and lc.labels[1].region is None
    with pytest.raises(ValidationError, match="trùng"):
        mv.LabelMap(labels=[mv.LabelMapEntry(label=1, gloss="a"), mv.LabelMapEntry(label=1, gloss="b")])


def test_select_matches_variants_and_flags_ambiguity() -> None:
    vocab = load_vocab()
    lm = mv.LabelMap(labels=[mv.LabelMapEntry(label=i, gloss=g) for i, g in enumerate(
        ["Chào", "Bố (cha)", "ba", "số 5", "má", "ăn", "máy bay", "khoẻ"])])
    videos = [mv.MultiVslVideo.parse(_name(s, lab)) for lab in range(8) for s in (1, 3, 4)]
    sel = mv.select(vocab, lm, videos)
    by = {(m.gloss, m.label): m for m in sel.matches}

    chao = by[("chào", 0)]
    assert chao.kind == "gloss" and not chao.flags and chao.per_split == {"train": 1, "val": 1, "test": 1}
    assert by[("bố", 1)].kind == "gloss"
    assert by[("bố", 2)].kind == "accepted"          # "ba" là cách viết khác của bố ...
    assert by[("ba", 2)].kind == "gloss"             # ... và cũng là số 3: cả hai đều bị cờ, không tự chọn
    assert any("cũng khớp" in f for f in by[("ba", 2)].flags)
    assert any("2 nhãn" in f for f in by[("bố", 1)].flags)
    assert by[("năm", 3)].kind == "number"
    assert by[("mẹ", 4)].kind == "qipedc"            # "má (giống: mẹ)" trên QIPEDC
    assert by[("đồ ăn", 5)].kind == "accepted" and by[("đồ ăn", 5)].needs_review
    assert by[("sức khỏe", 7)].kind == "accepted"    # "khoẻ" == "khỏe" (vị trí dấu thanh)
    assert all(m.label != 6 for m in sel.matches)    # "máy bay" không thuộc 31 từ
    assert "ILY" in sel.skipped_groups and "ILY" not in sel.missing
    assert "xin lỗi" in sel.missing and "chào" not in sel.missing
    assert all(f"_{6}.mp4" not in v for v in sel.needed_videos) and len(sel.needed_videos) == 7 * 3
    table = mv.selection_table(sel, vocab)
    assert "**không có**" in table and "ngoài VSL" in table


def test_region_rows_flags_variant_mismatch() -> None:
    rng = np.random.default_rng(0)
    refs = {"a": np.zeros(4), "b": np.full(4, 3.0), "c": np.full(4, -3.0)}

    def dist(x: np.ndarray, y: np.ndarray) -> float:
        return float(np.linalg.norm(x - y))

    near_a = [(f"MV{s:02d}", rng.normal(0, 0.1, 4)) for s in range(1, 7)]
    b_like_a = [(f"MV{s:02d}", rng.normal(0, 0.1, 4)) for s in range(1, 7)]       # "b" nhưng ký giống "a"
    rows = {r.gloss: r for r in mv.region_rows({"a": near_a, "b": b_like_a}, refs, dist)}
    assert rows["a"].flag == "" and rows["a"].nearest == "a" and rows["a"].own_nearest_share == 1.0
    assert rows["b"].flag == "lệch rõ" and rows["b"].nearest == "a" and rows["b"].n_signers == 6
    assert "lệch rõ" in mv.region_table(list(rows.values()))


def test_live_prep_matches_live_frame_path() -> None:
    frame = np.random.default_rng(0).integers(0, 255, (1080, 1920, 3), dtype=np.uint8)
    out = mv.live_prep(1280, 90)(frame)
    assert out.shape == (720, 1280, 3)
    small = np.zeros((480, 640, 3), np.uint8)
    assert mv.live_prep(1280, 90)(small).shape == (480, 640, 3)      # không phóng to


# ---------------------------------------------------------------------------
# Quay theo phiên, tách test khỏi train
# ---------------------------------------------------------------------------

def _raw(n: int = 3) -> np.ndarray:
    return np.zeros((n, L.RAW_DIM), np.float32)


def _meta(gloss: str = "ILY", signer: str = "S01", **kw: object) -> SampleMeta:
    e = load_vocab().find(gloss)
    base: dict[str, object] = dict(source="self", gloss=e.gloss, gloss_id=e.id, slug=e.slug, signer_id=signer,
                                   n_frames=3, timestamps_ms=[0, 1000, 2000], fps=1.0, frame_width=640,
                                   frame_height=480, aspect=4 / 3, valid_frames=[True] * 3,
                                   hands_detected=[1] * 3, target_duration_ms=2000)
    return SampleMeta(**{**base, **kw})


def test_sample_meta_split_folder() -> None:
    assert _meta().folder == "self" and _meta(split="train").folder == "self"
    assert _meta(split="test").folder == "self_test" and _meta(split="test").is_test
    with pytest.raises(ValidationError, match="tự quay"):
        _meta(source="qipedc", split="test", target_duration_ms=None)


def test_build_jobs_counts_and_shuffle() -> None:
    vocab = load_vocab()
    train = rs.build_jobs(vocab, 20, 0, seed=1)
    assert len(train) == 20 and {j.gloss for j in train} == {"ILY"}
    test = rs.build_jobs(vocab, 5, 5, seed=1)
    assert len(test) == 5 + 30 * 5
    counts = {g: sum(j.gloss == g for j in test) for g in vocab.labels}
    assert set(counts.values()) == {5}
    assert [j.gloss for j in test] != [j.gloss for j in rs.build_jobs(vocab, 5, 5, seed=2)]   # thứ tự đã trộn
    assert sum(a.gloss == b.gloss for a, b in zip(test, test[1:])) <= 2                      # hầu như không lặp liền


def test_session_saves_progress_and_resumes(tmp_path: Path) -> None:
    vocab = load_vocab()
    sess = rs.new_session("S01", "test", vocab, 1, 1, seed=3, frame_pipeline="live:1280x720_q90@15fps")
    sess.save(tmp_path)
    i = sess.next_index()
    assert i is not None
    job = sess.jobs[i]
    npy = rs.store_sample(sess, job, _raw(), _meta(job.gloss), tmp_path, mp_p50=72.0, slow=True)
    assert npy.parent.parent.name == "self_test"                       # mẫu test ở thư mục riêng
    _, meta = load_sample(npy)
    assert meta.split == "test" and meta.session_id == sess.session_id
    again = rs.find_resumable(tmp_path, "S01", "test")
    assert again is not None and again.done == 1 and again.mp_slow_samples == 1
    assert again.jobs[i].sample == npy.relative_to(tmp_path).as_posix() and again.jobs[i].mp_p50_ms == 72.0
    npy.unlink()                                                       # mẫu bị xoá tay -> quay lại lượt đó
    assert rs.find_resumable(tmp_path, "S01", "test").jobs[i].sample is None  # type: ignore[union-attr]
    assert rs.find_resumable(tmp_path, "S01", "train") is None
    other = next(j for j in sess.jobs if j.gloss != job.gloss)
    with pytest.raises(ValueError, match="không khớp"):
        rs.store_sample(sess, other, _raw(), _meta(job.gloss), tmp_path, 0.0, False)


def test_test_samples_never_reach_training(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import training.data as td

    monkeypatch.setattr(td, "signing_segment", lambda raw, ts, aspect: (0, len(raw) - 1))
    save_sample(_raw(), _meta("chào"), tmp_path, name="S01_old")                          # dữ liệu cũ, split None
    save_sample(_raw(), _meta("ILY", split="train", session_id="S01-train-1"), tmp_path, name="S01_tr")
    save_sample(_raw(), _meta("ILY", split="test", session_id="S01-test-1"), tmp_path, name="S01_te")
    train = td.load_clips(tmp_path, sources=("self",))
    assert sorted(c.name for c in train) == ["self/chao/S01_old", "self/ily/S01_tr"]
    test = td.load_clips(tmp_path, sources=("self",), split="test")
    assert [c.name for c in test] == ["self/ily/S01_te"]
    assert rs.check_test_isolation(tmp_path) == []

    # mẫu test bị đặt nhầm vào thư mục train: vẫn KHÔNG vào train, và bị --check báo
    wrong = tmp_path / "self" / "ily" / "S01_lac.npy"
    np.save(wrong, _raw())
    wrong.with_suffix(".json").write_text(_meta("ILY", split="test", session_id="S01-test-1").model_dump_json(),
                                          encoding="utf-8")
    assert sorted(c.name for c in td.load_clips(tmp_path, sources=("self",))) == ["self/chao/S01_old",
                                                                                  "self/ily/S01_tr"]
    problems = rs.check_test_isolation(tmp_path)
    assert any("S01_lac" in p for p in problems)


def test_isolation_flags_session_with_both_splits(tmp_path: Path) -> None:
    save_sample(_raw(), _meta("ILY", split="train", session_id="S01-x"), tmp_path, name="a")
    save_sample(_raw(), _meta("ILY", split="test", session_id="S01-x"), tmp_path, name="b")
    assert any("có cả test, train" in p for p in rs.check_test_isolation(tmp_path))
