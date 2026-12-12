"""Cổng phát hành: điều kiện, giấy thông hành gắn với đúng nội dung đã chấm, canary chưa đạt không nhận phiên nào."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.compose.prompt import PromptSpec, register_prompt
from backend.config import ROOT
from backend.llm.client import LLMClient
from backend.llm.mock import MockBackend
from backend.release import build_release
from backend.release.config import GateConfig, ReleaseConfig
from backend.release.gate import GateRecord, GateStore, gate_status, gate_subject, judge_gate, version_identity
from backend.release.gate import testset_id as dataset_id
from tests.test_live import FakePredictor, live_settings, mock_composer

GOOD = {"accuracy": 0.95, "macro_f1": 0.94, "false_per_100": 5.0}
NEW_PROMPT = "test-gate-prompt"


@pytest.fixture(scope="module", autouse=True)
def _prompt() -> None:
    from backend.compose.prompt import SYSTEM_PROMPT_TEMPLATE

    register_prompt(PromptSpec(NEW_PROMPT, SYSTEM_PROMPT_TEMPLATE + " "))


def bad_rules(canary: dict[str, float], first_pass: tuple[float, float] | None = None, **g: Any) -> set[str]:
    checks = judge_gate(GateConfig(**g), {"qipedc": GOOD}, {"qipedc": {**GOOD, **canary}}, first_pass)
    return {c.rule for c in checks if not c.passed}


# ---- điều kiện -------------------------------------------------------------------------------------------------
def test_gate_rules_limits() -> None:
    assert bad_rules({}) == set()
    assert bad_rules({"accuracy": 0.93}) == set()                       # thấp hơn đúng X = 2 điểm: đạt
    assert bad_rules({"accuracy": 0.929}) == {"accuracy"}
    assert bad_rules({"macro_f1": 0.919}) == {"macro_f1"}
    assert bad_rules({"accuracy": 0.91, "macro_f1": 0.90}, max_drop_pp=5) == set()     # X đọc từ cấu hình
    assert bad_rules({"false_per_100": 5.1}) == {"false_emission"}      # không cao hơn stable
    assert bad_rules({"false_per_100": 5.0}) == set()
    assert bad_rules({}, (0.90, 0.90)) == set()
    assert bad_rules({}, (0.90, 0.89)) == {"first_pass"}


def test_every_source_must_pass_and_empty_testset_fails() -> None:
    checks = judge_gate(GateConfig(), {"qipedc": GOOD, "self_test": GOOD},
                        {"qipedc": GOOD, "self_test": {**GOOD, "accuracy": 0.5}}, None)
    assert [(c.rule, c.source) for c in checks if not c.passed] == [("accuracy", "self_test")]
    assert [c.rule for c in judge_gate(GateConfig(), {}, {}, None) if not c.passed] == ["testset"]


def test_gate_x_lives_in_releases_toml() -> None:
    from backend.release import load_release_config

    g = load_release_config(ROOT / "backend" / "resources" / "releases.toml").gate
    assert g.max_drop_pp == 2.0 and g.max_false_emission_increase == 0 and g.max_first_pass_drop_pp == 0
    assert g.test_sources == ["qipedc", "self_test"]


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
    checks = judge_gate(c.gate, {"qipedc": GOOD}, {"qipedc": GOOD if passed else {**GOOD, "accuracy": 0.6}}, None)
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
    import backend.release.gate as gate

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
def test_first_pass_rate_counts_only_sequences_that_call_llm(tmp_path: Path) -> None:
    from backend.llm.client import LLMError
    from tools.release_gate import first_pass_rate

    s = live_settings(tmp_path).model_copy(update={"release_gate_dir": tmp_path / "g"})
    spec = world(tmp_path / "w")[0].versions["stable"]
    assert first_pass_rate(LLMClient(MockBackend(), s), s, spec, GateConfig()) == (1.0, 108)
    rate, _ = first_pass_rate(LLMClient(MockBackend(faults=["ok", "bad_json"]), s), s, spec, GateConfig())
    assert rate == 0.5
    with pytest.raises(LLMError):                                       # lỗi mạng: không chấm, không tính cho phiên bản
        first_pass_rate(LLMClient(MockBackend(faults=["ok", "api_error"]), s), s, spec, GateConfig())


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
