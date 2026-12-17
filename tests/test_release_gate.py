"""Cổng phát hành: điều kiện, giấy thông hành gắn với đúng nội dung đã chấm, canary chưa đạt không nhận phiên nào."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.compose.prompt import PromptSpec, register_prompt
from backend.config import ROOT
from backend.llm.client import LLMClient
from backend.llm.mock import MockBackend
from backend.release import build_release
from backend.release import noninferiority as ni
from backend.release.config import GateConfig, ReleaseConfig
from backend.release.gate import (
    GateRecord,
    GateStore,
    PairedScore,
    gate_status,
    gate_subject,
    judge_gate,
    version_identity,
)
from backend.release.gate import testset_id as dataset_id
from tests.test_live import FakePredictor, live_settings, mock_composer

N_CLIPS, PER_CLIP = 30, 40


def scores(acc_c: float = 1.0, acc_s: float = 1.0, false_c: int = 0, false_s: int = 0, signs: int = 300) -> PairedScore:
    """30 video x 40 cửa sổ; tỷ lệ đúng cho trước, câu sai rải đều trên các video."""
    n = N_CLIPS * PER_CLIP
    y, clip = np.repeat(np.arange(N_CLIPS), PER_CLIP), np.repeat(np.arange(N_CLIPS), PER_CLIP)
    spread = np.argsort(np.tile(np.arange(PER_CLIP), N_CLIPS), kind="stable")          # thứ tự lấy lần lượt từng video

    def pred(acc: float) -> np.ndarray:
        out = y.copy()
        out[spread[: round(n * (1 - acc))]] = N_CLIPS                                                              # đoán blank
        return out

    def false(k: int) -> np.ndarray:
        out = np.zeros(signs, dtype=int)
        out[:k] = 1
        return out

    return PairedScore(y=y, pred={"stable": pred(acc_s), "canary": pred(acc_c)}, window_clip=clip,
                       false={"stable": false(false_s), "canary": false(false_c)}, sign_clip=np.arange(signs) % N_CLIPS)


NEW_PROMPT = "test-gate-prompt"


@pytest.fixture(scope="module", autouse=True)
def _prompt() -> None:
    from backend.compose.prompt import SYSTEM_PROMPT_TEMPLATE

    register_prompt(PromptSpec(NEW_PROMPT, SYSTEM_PROMPT_TEMPLATE + " "))


def bad_rules(first_pass: tuple[list[bool], list[bool]] | None = None, gate: dict[str, Any] | None = None, **kw: Any) -> set[str]:
    fp = None if first_pass is None else (np.array(first_pass[0]), np.array(first_pass[1]))
    return {c.rule for c in judge_gate(GateConfig(**(gate or {})), {"qipedc": scores(**kw)}, fp) if not c.passed}


# ---- thống kê --------------------------------------------------------------------------------------------------
def test_tango_bounds() -> None:
    z = ni.z_one_sided(0.95)
    for n in (200, 300):                                                # không cặp nào khác nhau: công thức đóng -z^2/(n+z^2)
        assert ni.tango_lower(0, 0, n) == pytest.approx(-z * z / (n + z * z), abs=1e-6)
    assert ni.tango_upper(3, 9, 200) == pytest.approx(-ni.tango_lower(9, 3, 200))
    assert ni.tango_lower(9, 3, 200) < (9 - 3) / 200 < ni.tango_upper(9, 3, 200)
    # gần khoảng Wald khi mẫu lớn
    b, c, n = 400, 380, 10_000
    wald = (b - c) / n - z * np.sqrt((b + c) / n - ((b - c) / n) ** 2) / np.sqrt(n)
    assert ni.tango_lower(b, c, n) == pytest.approx(wald, abs=2e-4)


def test_noninferiority_error_rate_at_the_margin() -> None:
    """Canary kém đúng bằng biên: chỉ khoảng 5% số lần lọt qua cổng (mức ý nghĩa của kiểm định)."""
    from tools.gate_aa import block_rate

    rng = np.random.default_rng(1)
    assert 0.93 <= block_rate(300, 0.10, 0.13, 0.03, 0.0, 4000, rng) <= 0.98
    assert block_rate(300, 0.02, 0.02, 0.03, 0.0, 4000, rng) < 0.3 < block_rate(300, 0.10, 0.10, 0.03, 0.0, 4000, rng)


def test_macro_f1_matches_training_evaluate() -> None:
    from backend.vocab import load_vocab
    from training.evaluate import evaluate

    labels = load_vocab().labels
    rng = np.random.default_rng(0)
    y, p = rng.integers(0, len(labels), 500), rng.integers(0, len(labels) + 1, 500)
    p = np.where(rng.random(500) < 0.7, y, p)
    want = evaluate(y, p, len(labels), labels=labels)["chung"]["macro_f1"]
    assert ni.macro_f1_by_weight(y, p, np.arange(500) % 30, np.ones((1, 30)))[0] == pytest.approx(want)


def test_false_by_sign_agrees_with_stream_score() -> None:
    from tools.release_gate import false_by_sign
    from training.latency import score

    signs = [(0, 100.0, 900.0), (1, 1000.0, 1900.0), (2, 2000.0, 2900.0)]
    em = [(50, 0), (500, 0), (600, 4), (1500, 3), (1600, 1), (2500, 2)]        # sớm; đúng + thừa; sai trước rồi đúng; đúng
    f = false_by_sign(signs, em)
    assert f.tolist() == [2, 2, 0]
    sc = score(signs, em, 0.0)
    assert f.sum() == sc["emissions"] - round(sc["recall"] * len(signs))


# ---- điều kiện -------------------------------------------------------------------------------------------------
def test_gate_blocks_on_the_confidence_bound_not_the_point_estimate() -> None:
    assert bad_rules() == set()
    assert bad_rules(acc_c=0.995) == set()
    assert bad_rules(acc_c=0.97) == {"accuracy"}                        # đoán blank: F1 mỗi từ chỉ giảm khoảng một nửa
    assert bad_rules(acc_c=0.95) == {"accuracy", "macro_f1"}
    assert bad_rules(acc_c=0.97, gate={"max_drop_pp": 5}) == set()      # X đọc từ cấu hình
    assert bad_rules(acc_c=0.90, acc_s=0.90) == set()                   # sai y hệt stable: hiệu bằng 0
    ok = [True] * 300
    assert bad_rules((ok, ok)) == set()
    few, many = [False] * 2 + [True] * 298, [False] * 9 + [True] * 291
    assert bad_rules((ok, few)) == set()                                # -0,7 điểm, cận trong biên 3
    assert bad_rules((ok, many)) == {"first_pass"}                      # điểm ước lượng đúng -3, cận dưới vượt biên
    assert bad_rules((ok, many), gate={"first_pass_margin_pp": 8}) == set()


def test_false_emission_margin_and_sample_size() -> None:
    assert bad_rules(false_c=3) == {"false_emission"}                   # đúng 1 trên 100 nhưng cận trên vượt
    assert bad_rules(false_c=3, false_s=3) == set()
    assert bad_rules(false_c=0, false_s=9) == set()                     # tốt hơn stable
    assert bad_rules(signs=60) == {"false_emission"}                    # 60 lượt ký: không đủ để kết luận dù 0 lần phát nhầm


def test_every_source_must_pass_and_empty_testset_fails() -> None:
    checks = judge_gate(GateConfig(), {"qipedc": scores(), "self_test": scores(acc_c=0.5)}, None)
    assert {(c.rule, c.source) for c in checks if not c.passed} == {("accuracy", "self_test"), ("macro_f1", "self_test")}
    assert [c.rule for c in judge_gate(GateConfig(), {}, None) if not c.passed] == ["testset"]


def test_margins_live_in_releases_toml_with_history() -> None:
    from backend.release import load_release_config

    g = load_release_config(ROOT / "backend" / "resources" / "releases.toml").gate
    assert (g.max_drop_pp, g.first_pass_margin_pp, g.false_emission_margin_pp, g.confidence) == (2.0, 3.0, 1.0, 0.95)
    assert g.first_pass_n >= 200 and g.test_sources == ["qipedc", "self_test"]
    assert g.max_drop_history[-1].value == g.max_drop_pp
    with pytest.raises(ValueError, match="max_drop_history"):           # đổi X phải ghi lại giá trị cũ và mới
        GateConfig.model_validate({**g.model_dump(), "max_drop_pp": 4.0})
    with pytest.raises(ValueError):
        GateConfig(first_pass_n=100)


# ---- giấy thông hành ---------------------------------------------------------------------------------------------
def world(tmp_path: Path, prompt: str = "v1") -> tuple[ReleaseConfig, dict[str, Path], Path, GateStore]:
    dirs = {}
    for n in ("stable", "canary"):
        d = tmp_path / "models" / n
        d.mkdir(parents=True)
        (d / "model.pt").write_bytes(f"w-{n}".encode())
        (d / "bundle.json").write_text("{}", encoding="utf-8")
        dirs[n] = d
    data = tmp_path / "raw"
    (data / "qipedc" / "chao").mkdir(parents=True)
    (data / "qipedc" / "chao" / "a.npy").write_bytes(b"123")
    c = ReleaseConfig.model_validate({
        "router": {"canary_percent": 100},
        "versions": {"stable": {"bundle": str(dirs["stable"]), "prompt": "v1", "schema": "v1"},
                     "canary": {"bundle": str(dirs["canary"]), "prompt": prompt, "schema": "v1"}}})
    return c, dirs, data, GateStore(tmp_path / "logs" / "gate")


def write_pass(c: ReleaseConfig, dirs: dict[str, Path], data: Path, store: GateStore, llm: str = "mock",
               passed: bool = True) -> None:
    sub = gate_subject(version_identity(c.versions["stable"], dirs["stable"]),
                       version_identity(c.versions["canary"], dirs["canary"]), c.gate, llm, data)
    checks = judge_gate(c.gate, {"qipedc": scores(acc_c=1.0 if passed else 0.6)}, None)
    store.save(c.versions["canary"], GateRecord(passed=passed, checks=checks, subject=sub, versions={}))


def test_record_missing_passed_failed(tmp_path: Path) -> None:
    c, d, data, store = world(tmp_path)

    def status() -> Any:
        return gate_status(c, d["stable"], d["canary"], store, "mock", data)

    assert not status().allowed and "chưa qua cổng" in status().reason
    write_pass(c, d, data, store)
    assert status().allowed
    write_pass(c, d, data, store, passed=False)
    assert not status().allowed and "accuracy" in status().reason
    assert len((store.folder / "history.jsonl").read_text("utf-8").splitlines()) == 2


def test_record_is_void_when_anything_changes(tmp_path: Path) -> None:
    c, d, data, store = world(tmp_path)
    write_pass(c, d, data, store)

    def reason() -> str:
        st = gate_status(c, d["stable"], d["canary"], store, "mock", data)
        assert not st.allowed
        return st.reason

    (d["canary"] / "model.pt").write_bytes(b"da train lai, cung ten thu muc")
    assert "canary" in reason()
    write_pass(c, d, data, store)
    (d["stable"] / "model.pt").write_bytes(b"stable moi")
    assert "stable" in reason()
    write_pass(c, d, data, store)
    (data / "self_test" / "chao").mkdir(parents=True)
    (data / "self_test" / "chao" / "s01.npy").write_bytes(b"1")         # thêm mẫu S01 -> phải chấm lại
    assert "tập test" in reason()
    write_pass(c, d, data, store)
    c.gate.max_drop_pp = 1.0
    assert "điều kiện cổng" in reason()


def test_mock_record_not_valid_for_real_llm_only_when_text_changes(tmp_path: Path) -> None:
    c, d, data, store = world(tmp_path / "a", NEW_PROMPT)
    write_pass(c, d, data, store, llm="mock")
    assert gate_status(c, d["stable"], d["canary"], store, "mock", data).allowed
    st = gate_status(c, d["stable"], d["canary"], store, "real", data)
    assert not st.allowed and "LLM" in st.reason
    c2, d2, data2, store2 = world(tmp_path / "b")                        # chỉ đổi gói mô hình: cổng không gọi LLM
    write_pass(c2, d2, data2, store2, llm="mock")
    assert gate_status(c2, d2["stable"], d2["canary"], store2, "real", data2).allowed


def test_testset_id_tracks_files(tmp_path: Path) -> None:
    _, _, data, _ = world(tmp_path)
    a = dataset_id(["qipedc"], data)
    (data / "qipedc" / "chao" / "b.npy").write_bytes(b"1")
    assert dataset_id(["qipedc"], data) != a
    assert dataset_id(["qipedc", "multi_vsl_test"], tmp_path / "khong-co") == dataset_id(["self_test"], tmp_path / "x")


# ---- máy chủ -----------------------------------------------------------------------------------------------------
def build(tmp_path: Path, c: ReleaseConfig, store: GateStore, **kw: Any) -> Any:
    s = live_settings(tmp_path).model_copy(update={"release_gate_dir": store.folder})
    return build_release(s, predictor=FakePredictor(), composer=mock_composer(s, tmp_path), cfg=c,
                         loader=lambda p: FakePredictor(), **kw)


def test_server_runs_stable_only_until_gate_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.release import gate

    c, d, data, store = world(tmp_path)
    monkeypatch.setattr(gate, "testset_id", lambda sources, root=data: dataset_id(sources, data))
    rel = build(tmp_path, c, store)
    assert {rel.assign(secrets.token_hex(4)).name for _ in range(200)} == {"stable"}        # router đặt 100%
    st = rel.status()
    assert not st["canary_configured"] and st["gate"]["allowed"] is False and "chưa qua cổng" in st["gate"]["reason"]
    with pytest.raises(ValueError, match="cổng phát hành"):
        rel.resume("cố bật")
    with pytest.raises(ValueError):
        rel.rollback("không có canary")
    write_pass(c, d, data, store)
    rel2 = build(tmp_path, c, store)
    assert {rel2.assign(secrets.token_hex(4)).name for _ in range(200)} == {"canary"} and rel2.status()["gate"]["allowed"]
    write_pass(c, d, data, store, passed=False)
    assert "canary" not in build(tmp_path, c, store).versions


def test_gate_bypass_is_code_only() -> None:
    """Không có biến môi trường hay khóa cấu hình nào tắt được cổng."""
    from backend.config import Settings

    assert not [f for f in Settings.model_fields if "gate" in f and f != "release_gate_dir"]
    assert "enabled" not in GateConfig.model_fields
    with pytest.raises(ValueError):
        GateConfig(enabled=False)                                       # type: ignore[call-arg]


# ---- chấm: pass schema lần đầu + tập test ------------------------------------------------------------------------
def test_first_pass_pairs_call_both_sides_on_the_same_sequences(tmp_path: Path) -> None:
    from backend.llm.client import LLMError
    from tools.release_gate import first_pass_pairs

    s = live_settings(tmp_path).model_copy(update={"release_gate_dir": tmp_path / "g"})
    spec = world(tmp_path / "w")[0].versions["stable"]
    specs = {"stable": spec, "canary": spec}
    good = MockBackend()
    a, b = first_pass_pairs(LLMClient(good, s), s, specs, GateConfig())
    assert a.all() and b.all() and len(a) == len(b) == 300 and good.calls == 600
    first, second = good.requests[0], good.requests[1]
    assert first == second                                              # hai lần gọi liền nhau là cùng một câu
    a, b = first_pass_pairs(LLMClient(MockBackend(faults=["ok", "bad_json"]), s), s, specs, GateConfig())
    assert a.mean() == b.mean() == 0.5 and not (a & b).any()            # thứ tự gọi đổi bên ở mỗi câu
    with pytest.raises(LLMError):                                       # lỗi mạng: không chấm, không tính cho phiên bản
        first_pass_pairs(LLMClient(MockBackend(faults=["ok", "api_error"]), s), s, specs, GateConfig())
    a, _ = first_pass_pairs(LLMClient(MockBackend(), s), s, specs, GateConfig(), workers=4)
    assert a.all()


def test_multi_vsl_test_source_uses_only_the_authors_test_signers(monkeypatch: pytest.MonkeyPatch) -> None:
    import training.data
    from data_collection.multi_vsl import OFFICIAL_SPLIT, signer_id
    from tools.release_gate import load_test_clips

    everyone = [SimpleNamespace(signer=signer_id(s)) for v in OFFICIAL_SPLIT.values() for s in v]
    monkeypatch.setattr(training.data, "load_clips", lambda sources: everyone if sources == ("multi_vsl",) else [])
    got = {c.signer for c in load_test_clips("multi_vsl_test")}
    assert got == {signer_id(s) for s in OFFICIAL_SPLIT["test"]} and len(got) == 5


# ---- bộ chuỗi gloss cố định --------------------------------------------------------------------------------------
def test_fixed_gloss_sequences_match_generator_and_spec() -> None:
    from backend.vocab import load_vocab
    from experiments import gloss_sequences as gs

    text = gs.PATH.read_text(encoding="utf-8")
    assert text == gs.dumps(gs.build())                                 # file khớp seed
    rows = json.loads(text)["sequences"]
    assert len(rows) == 120 and {r["n"] for r in rows} == {1, 2, 3, 4, 5}
    assert {g for r in rows for g, _ in r["glosses"]} == set(load_vocab().labels)           # đủ 31 từ
    assert sum(r["n_low"] > 0 for r in rows) == 40
    for r in rows:
        assert sum(c < 0.6 for _, c in r["glosses"]) == r["n_low"] and len(r["glosses"]) == r["n"]
    assert len({tuple(g for g, _ in r["glosses"]) for r in rows}) == 120


def test_gate_sequences_are_fixed_balanced_and_disjoint_from_v1() -> None:
    from experiments import gloss_sequences as gs

    text = gs.GATE_PATH.read_text(encoding="utf-8")
    assert text == gs.dumps(gs.build_gate())
    rows = json.loads(text)["sequences"]
    keys = [tuple(g for g, _ in r["glosses"]) for r in rows]
    assert len(rows) == len(set(keys)) == 1200
    assert not set(keys) & {tuple(g for g, _ in r["glosses"]) for r in gs.load()["sequences"]}
    for n in (200, 300, 600, 1200):                                     # N chuỗi đầu luôn cân bằng độ dài
        assert [sum(r["n"] == k for r in rows[:n]) for k in (2, 3, 4, 5)] == [n // 4] * 4
