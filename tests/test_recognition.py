from __future__ import annotations

import json
import math
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import ValidationError

from backend.keypoints import layout as L
from backend.keypoints.normalize import join_raw
from backend.keypoints.window import WINDOW_FRAMES, WINDOW_MS, resample_sequence
from backend.recognition.bundle import BLANK, BundleConfig, StreamParams, load_bundle, save_bundle
from backend.recognition.features import FEATURE_DIM, window_features
from backend.recognition.models import build_model
from backend.recognition.online import OnlineRecognizer, StabilityGate
from backend.recognition.validator import GlossValidator
from backend.schemas.gloss import GlossPrediction
from backend.validation_log import ValidationLogger
from backend.vocab import load_vocab
from tests.conftest import make_parts
from training.data import AugmentConfig, Clip, augment_features, blank_span, positive_span, WindowConfig

OK = {"gloss": "chào", "confidence": 0.9, "window_start_ms": 0, "window_end_ms": 2667}


# ---- GlossPrediction ---------------------------------------------------------

def test_gloss_prediction_valid_and_canonical() -> None:
    g = GlossPrediction(**{**OK, "gloss": unicodedata.normalize("NFD", "Đi Học")})
    assert g.gloss == "đi học"


@pytest.mark.parametrize("bad", [
    {"gloss": "đồ uống"},                     # nhãn của từ điển cũ (v2)
    {"gloss": "cảm ơn"},
    {"gloss": 3},
    {"confidence": 1.2},
    {"confidence": -0.1},
    {"confidence": math.nan},
    {"confidence": "0.9"},                    # strict: không nhận chuỗi
    {"window_end_ms": 0},                     # end ≤ start
    {"window_start_ms": -5},
    {"extra": 1},
])
def test_gloss_prediction_rejects(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GlossPrediction(**{**OK, **bad})


def test_gloss_validator_logs_and_skips(tmp_path: Path) -> None:
    log = ValidationLogger(tmp_path / "v.jsonl", stage="gloss", version="test")
    v = GlossValidator(log)
    assert v.check(OK) is not None
    assert v.check({**OK, "gloss": "đồ uống"}) is None
    assert v.reject_rate == 0.5
    rec = json.loads((tmp_path / "v.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert rec["stage"] == "gloss" and rec["field"] == "gloss" and "đồ uống" in json.dumps(rec, ensure_ascii=False)
    off = GlossValidator(enabled=False).check({**OK, "gloss": "đồ uống"})
    assert off is not None and off.gloss == "đồ uống"     # Thí nghiệm B: lỗi đi tiếp nguyên trạng


# ---- StabilityGate -----------------------------------------------------------

def _p(k: int, p: float, n: int = 4) -> np.ndarray:
    out = np.full(n, (1 - p) / (n - 1))
    out[k] = p
    return out


def test_gate_needs_n_stable_and_no_repeat() -> None:
    gate = StabilityGate(StreamParams(stride_ms=100, n_stable=2, threshold=0.6), blank_index=3)
    seq = [_p(0, 0.7), _p(0, 0.8), _p(0, 0.9), _p(0, 0.9)]
    out = [gate.update(p) for p in seq]
    assert out[0] is None and out[1] == (0, pytest.approx(0.75)) and out[2] is None and out[3] is None
    assert gate.update(_p(3, 0.9)) is None                 # blank mở khóa
    assert gate.update(_p(0, 0.9)) is None and gate.update(_p(0, 0.9)) is not None   # ký lại cùng từ


def test_gate_threshold_and_early_accept() -> None:
    gate = StabilityGate(StreamParams(stride_ms=100, n_stable=3, threshold=0.6, early_threshold=0.95), blank_index=3)
    assert gate.update(_p(1, 0.55)) is None                 # dưới ngưỡng
    assert gate.update(_p(1, 0.97)) == (1, pytest.approx(0.97))   # chấp nhận sớm
    assert gate.update(_p(2, 0.7)) is None                  # đổi từ: đếm lại


# ---- OnlineRecognizer --------------------------------------------------------

class ScriptedPredictor:
    """Giả lập mô hình: trả xác suất theo kịch bản thời gian, ghi lại các cửa sổ đã nhận."""

    def __init__(self, labels: list[str], script: dict[int, int]) -> None:
        self.labels = labels
        self.blank_index = len(labels) - 1
        self.config = SimpleNamespace(stream=None)
        self.script = script
        self.seen: list[np.ndarray] = []

    def predict_proba(self, feats: np.ndarray) -> np.ndarray:
        self.seen.append(feats)
        k = self.script.get(len(self.seen), self.blank_index)
        return _p(k, 0.9, len(self.labels))[None]


def test_online_recognizer_emits_validated_prediction() -> None:
    labels = ["chào", "đồ uống", "bạn", BLANK]
    pred = ScriptedPredictor(labels, {3: 0, 4: 0, 6: 1, 7: 1})   # cửa sổ 6–7: nhãn không còn trong vocab
    val = GlossValidator()
    rec = OnlineRecognizer(pred, StreamParams(stride_ms=100, n_stable=2, threshold=0.6), validator=val)  # type: ignore[arg-type]
    raw = join_raw(make_parts())
    out = [rec.push(raw, int(i * 1000 / 30)) for i in range(150)]
    emitted = [g for g in out if g is not None]
    assert [g.gloss for g in emitted] == ["chào"]
    g = emitted[0]
    assert g.window_start_ms == max(0, g.window_end_ms - WINDOW_MS)   # đầu luồng: kẹp về 0
    assert val.rejected["value_error"] == 1                  # "đồ uống" bị chặn ở cổng
    assert all(f.shape == (WINDOW_FRAMES, FEATURE_DIM) for f in pred.seen)
    # suy luận theo stride 100 ms sau thời gian khởi động 1.33 s
    assert 100 <= len(pred.seen) * 100 <= 5000 - WINDOW_MS // 2 + 200


def test_online_rejects_non_increasing_time() -> None:
    rec = OnlineRecognizer(ScriptedPredictor(["chào", BLANK], {}))  # type: ignore[arg-type]
    raw = join_raw(make_parts())
    rec.push(raw, 10)
    with pytest.raises(ValueError):
        rec.push(raw, 10)


# ---- gói mô hình ---------------------------------------------------------------

def test_bundle_roundtrip(tmp_path: Path) -> None:
    labels = load_vocab().labels + [BLANK]
    model = build_model("lstm", FEATURE_DIM, len(labels), d=16, layers=1)
    cfg = BundleConfig(version="t1", arch="lstm", arch_kwargs={"d": 16, "layers": 1}, labels=labels, vocab_version=3)
    folder = save_bundle(model, cfg, tmp_path)
    p = load_bundle(folder)
    probs = p.predict_proba(np.zeros((WINDOW_FRAMES, FEATURE_DIM), np.float32))
    assert probs.shape == (1, len(labels)) and abs(probs.sum() - 1) < 1e-5
    bad = json.loads((folder / "bundle.json").read_text(encoding="utf-8"))
    bad["window_frames"] = 30
    (folder / "bundle.json").write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ValueError, match="huấn luyện lại"):
        load_bundle(folder)


@pytest.mark.parametrize("arch", ["lstm", "transformer"])
def test_models_forward(arch: str) -> None:
    import torch
    m = build_model(arch, FEATURE_DIM, 31)
    assert m(torch.zeros(2, WINDOW_FRAMES, FEATURE_DIM)).shape == (2, 31)


# ---- cửa sổ và tăng cường ------------------------------------------------------

def test_resample_span_clamps_outside() -> None:
    t = np.arange(10) * 100.0
    raw = np.zeros((10, L.RAW_DIM), np.float32)
    raw[:, 0] = 1 + t / 1000
    out = resample_sequence(raw, t, 5, span_ms=(-400, 400))
    np.testing.assert_allclose(out[:, 0], [1.0, 1.0, 1.0, 1.2, 1.4], atol=1e-6)


def _clip(seg: tuple[float, float]) -> Clip:
    t = np.arange(120) * 1000 / 30
    raw = np.stack([join_raw(make_parts(seed=i)) for i in range(120)])
    return Clip(raw, t, 1.0, 0, "chào", "qipedc", "qipedc", seg, "x")


def test_positive_and_blank_spans() -> None:
    rng = np.random.default_rng(0)
    clip = _clip((1000.0, 2800.0))
    cfg = WindowConfig()
    for _ in range(200):
        s, e = positive_span(clip, rng, cfg)
        cut = 0.1 * 1800 + 1e-6
        assert s <= 1000 + cut and e >= 2800 - cut
        bs, be = blank_span(clip, rng, cfg)
        overlap = max(0.0, min(be, 2800) - max(bs, 1000))
        assert overlap <= 0.2 * 1800 + 1e-6


def test_augment_keeps_missing_parts_zero() -> None:
    raw = np.stack([join_raw(make_parts(seed=i, left=False)) for i in range(10)])
    feat = window_features(raw, np.arange(10) * 33.0, 1.0)
    out = augment_features(feat, np.random.default_rng(1), AugmentConfig(hand_drop_p=0.0, mp_noise=0.0))
    assert np.all(out[:, L.FEAT_LEFT] == 0) and np.any(out[:, L.FEAT_RIGHT] != 0)
    assert not np.allclose(out, feat)


def test_latency_score_counts_first_emission_per_sign() -> None:
    from training.latency import score

    signs = [(0, 1000.0, 2000.0), (1, 3000.0, 4000.0)]
    # từ 1: đúng lúc 1800 (trước khi tay dừng -> trễ âm) + một lần phát thừa; từ 2: phát sai nhãn
    emissions = [(500, 5), (1800, 0), (1900, 0), (4100, 2)]
    r = score(signs, emissions, delay_ms=100.0)
    assert r["recall"] == 0.5 and r["precision"] == 0.25
    assert r["p50_ms"] == pytest.approx(-100.0)
    assert r["wrong_first"] == 1 and r["extra"] == 2     # 1 phát thừa + 1 phát trước từ đầu tiên


def test_stress_levels_scale_augmentation() -> None:
    from training.stress import scaled

    base, strong = scaled(1.0), scaled(2.5)
    assert base == AugmentConfig(fps_p=0.0, mp_noise=0.0, mp_noise_p=0.0)   # "FPS gốc", không nhiễu thật
    assert scaled(1.0, mp=2.0).mp_noise == 2.0 and scaled(1.0, mp=2.0).mp_noise_p == 1.0
    assert strong.rot_deg == pytest.approx(30.0) and strong.hand_drop_max == 20
    assert strong.hand_drop_p <= 0.9


def test_real_latency_refuses_signer_seen_in_training(tmp_path: Path) -> None:
    from training.latency import main as latency_main

    labels = load_vocab().labels + [BLANK]
    model = build_model("lstm", FEATURE_DIM, len(labels), d=16, layers=1)
    cfg = BundleConfig(version="t2", arch="lstm", arch_kwargs={"d": 16, "layers": 1}, labels=labels, vocab_version=3,
                       training={"mode": "signer", "train_signers": ["S01", "S02"]})
    folder = save_bundle(model, cfg, tmp_path)
    with pytest.raises(SystemExit, match="có trong tập train"):
        latency_main(["--bundle", str(folder), "--signer", "S02"])


def test_subsample_fps_simulates_live_rate() -> None:
    from training.data import subsample_fps

    rng = np.random.default_rng(0)
    ts = np.arange(0, 3000, 1000 / 30)                     # 30 FPS, 3 s
    raw = np.arange(len(ts), dtype=np.float32)[:, None].repeat(4, 1)
    for fps in (8.0, 10.0, 15.0):
        sub_raw, sub_ts = subsample_fps(raw, ts, fps, rng)
        rate = 1000 / np.median(np.diff(sub_ts))
        assert abs(rate - fps) / fps < 0.3 and np.all(np.diff(sub_ts) > 0)
        assert np.array_equal(sub_raw[:, 0], np.searchsorted(ts, sub_ts))   # frame thật, không bịa
    slow_ts = np.arange(0, 3000, 1000 / 6)                 # đã thưa hơn 8 FPS: giữ nguyên
    assert len(subsample_fps(raw[: len(slow_ts)], slow_ts, 10.0, rng)[1]) == len(slow_ts)
    from training.stress import scaled
    assert scaled(1.0, fps_p=1.0).fps_p == 1.0 and scaled(1.0).fps_p == 0.0


def test_mediapipe_noise_matches_measured_structure() -> None:
    from training.data import MP_NOISE, mediapipe_noise

    rng = np.random.default_rng(3)
    offs, drops = zip(*(mediapipe_noise(80, rng) for _ in range(400)))
    off, drop = np.concatenate(offs), np.concatenate(drops)
    per_frame = np.linalg.norm(off, axis=3).mean(axis=2)                  # (frame, tay)
    jump = per_frame > 0.1
    assert 0.3 * MP_NOISE["jump_frac"] < jump.mean() < 3 * MP_NOISE["jump_frac"]
    assert 0.3 * MP_NOISE["drop_frac"] < drop.mean() < 3 * MP_NOISE["drop_frac"]
    calm_y = off[..., 1][~jump].std()
    assert 0.5 * MP_NOISE["calm_rigid"][1] < calm_y < 3 * MP_NOISE["calm_rigid"][1]
    held, _ = mediapipe_noise(80, rng, hold=3)                             # live ~10 FPS: giữ 3 frame cửa sổ
    assert np.array_equal(held[0], held[2]) and not np.array_equal(held[2], held[3])
    assert mediapipe_noise(80, rng, k=0.0)[0].std() == 0


def test_evaluate_uses_bundle_labels_and_separates_asl_extra() -> None:
    """Gói cũ 30 lớp (blank = 30) không được đọc lớp 30 thành ILY; ILY có nhóm riêng, không lẫn vào 30 từ VSL."""
    from training.evaluate import evaluate, group_ids
    from training.stress import to_bundle_space

    vocab = load_vocab()
    old = vocab.labels[:30]
    g = group_ids(vocab.labels)
    assert g["asl_extra"] == [30] and 30 not in g["VSL"] and 30 not in g["từ thường"] and len(g["VSL"]) == 30
    y = np.array([0, 5, 30, 31, 31])                      # theo từ điển: chào, bạn, ILY, blank, blank
    yb, keep = to_bundle_space(y, vocab.labels, 31, old + [BLANK])
    assert keep.tolist() == [True, True, False, True, True] and yb.tolist() == [0, 5, 30, 30]
    rep = evaluate(yb, np.array([0, 5, 30, 0]), 30, labels=old)
    assert rep["VSL"]["accuracy"] == 1.0 and rep["asl_extra"]["n"] == 0 and rep["blank_recall"] == 0.5
    assert all(c["pred"] != "ILY" for c in rep["top_confusions"])
    yn, _ = to_bundle_space(y, vocab.labels, 31, vocab.labels + [BLANK])
    rep = evaluate(yn, np.array([0, 5, 22, 31, 31]), 31)
    assert rep["asl_extra"]["accuracy"] == 0.0 and rep["VSL"]["accuracy"] == 1.0
    assert {"true": "ILY", "pred": "ba", "count": 1, "in_numbers": False} in rep["top_confusions"]
    with pytest.raises(ValueError):
        evaluate(yb, yb, 31, labels=old)                   # blank_index phải khớp số lớp của gói
