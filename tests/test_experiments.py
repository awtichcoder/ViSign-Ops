"""Thí nghiệm GĐ7: từ chối chạy với mock nếu không có --allow-mock, đánh dấu kết quả mock, bơm lỗi có seed, hạn mức gọi LLM."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from backend.config import Settings
from backend.llm.client import LLMClient, LLMError
from backend.llm.mock import MockBackend
from backend.recognition.validator import GlossValidator
from experiments import exp_a_retry as A
from experiments import exp_b_tool_validation as B
from experiments import exp_c_canary as C
from experiments import report
from experiments.common import (
    GuardedClient,
    MockNotAllowed,
    StopExperiment,
    guard_backend,
    mcnemar_p,
    read_jsonl,
    wilson,
)
from experiments.gloss_sequences import load

MOCK = Settings(_env_file=None, mock_llm=True)                  # type: ignore[call-arg]


@pytest.fixture(autouse=True)
def _mock_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for mod in (A, B, C):
        monkeypatch.setattr(mod, "get_settings", lambda: MOCK)


def latest(out: Path, name: str) -> dict[str, Any]:
    return json.loads(next(out.glob(f"{name}_*_MOCK.json")).read_text(encoding="utf-8"))


# ---- chung --------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mod", [A, B, C])
def test_scripts_refuse_mock_without_flag(mod: Any, tmp_path: Path) -> None:
    with pytest.raises(MockNotAllowed, match="--allow-mock"):
        mod.main(["--out", str(tmp_path)])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mod", [A, B, C])
def test_plan_never_calls_llm(mod: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(LLMClient, "from_settings", lambda *a, **k: pytest.fail("--plan không được tạo client"))
    assert mod.main(["--plan", "--out", str(tmp_path)]) == 0
    assert "calls_" in capsys.readouterr().out and not list(tmp_path.iterdir())


def test_guard_labels_real_and_mock() -> None:
    real = guard_backend(Settings(_env_file=None, mock_llm=False, openai_model="m-x"), False, "x")  # type: ignore[call-arg]
    assert real["llm_backend"] == "real" and real["model"] == "m-x" and real["warning"] is None
    mock = guard_backend(MOCK, True, "x")
    assert mock["llm_backend"] == "mock" and mock["allow_mock"] and "KHÔNG phải" in mock["warning"]


def test_guarded_client_stops_on_budget_and_on_repeated_errors() -> None:
    msgs = [{"role": "user", "content": "chào:0.9|bạn:0.9"}]
    g = GuardedClient(LLMClient(MockBackend(), MOCK), max_calls=2)
    g.complete(msgs), g.complete(msgs)
    with pytest.raises(StopExperiment, match="hạn mức"):
        g.complete(msgs)
    assert g.calls == 2 and g.backend_kind == "mock"
    bad = GuardedClient(LLMClient(MockBackend(faults=["api_error"]), MOCK), max_calls=99, max_errors=3)
    for _ in range(2):
        with pytest.raises(LLMError):
            bad.complete(msgs)
    with pytest.raises(StopExperiment, match="liên tiếp"):
        bad.complete(msgs)
    live = GuardedClient(LLMClient(MockBackend(), MOCK), max_calls=0, raise_on_stop=False)     # trong máy chủ live
    with pytest.raises(LLMError):
        live.complete(msgs)
    assert live.stopped


def test_statistics() -> None:
    lo, hi = wilson(8, 10)                                         # type: ignore[misc]
    assert (round(lo, 3), round(hi, 3)) == (0.490, 0.943)
    assert wilson(0, 10)[0] == 0 and wilson(0, 0) is None          # type: ignore[index]
    assert mcnemar_p(0, 0) == 1 and round(mcnemar_p(0, 6), 5) == 0.03125 and mcnemar_p(5, 5) == 1


# ---- A --------------------------------------------------------------------------------------------------------------
def test_exp_a_conditions_match_the_spec() -> None:
    assert A.CONDITIONS == {"no_retry": (0, False), "retry1": (1, False), "retry3": (3, False), "retry3_err": (3, True)}
    assert A.LEVELS == ("format", "format+semantic")
    rows = [r for r in load()["sequences"] if r["n"] >= 2]
    js = A.jobs(rows, 1)
    assert js == A.jobs(rows, 1) and len(js) == len(set(js)) == 108 * 8
    assert A.plan(rows, 1, MOCK)["calls_min"] == 864 and A.plan(rows, 1, MOCK)["calls_max"] == 108 * 2 * 11


def test_exp_a_runs_marked_mock(tmp_path: Path) -> None:
    assert A.main(["--allow-mock", "--out", str(tmp_path), "--limit", "6", "--faults", "bad_json,ok,ok"]) == 0
    data = latest(tmp_path, A.NAME)
    assert data["meta"]["llm_backend"] == "mock" and len(data["cells"]) == 8 and data["complete"]
    md = next(tmp_path.glob("*_MOCK.md")).read_text(encoding="utf-8")
    assert "CẢNH BÁO" in md and "llm_backend: `mock`" in md
    errors = read_jsonl(next(tmp_path.glob("*_MOCK_errors.jsonl")))
    assert errors and all(r["llm_backend"] == "mock" for r in errors)


class Scripted(MockBackend):
    """Lần thử đầu suy diễn ý (đúng format, sai semantic); chỉ sửa khi được báo lỗi."""

    def complete(self, messages: Any, **kw: Any) -> Any:
        told = any(m["role"] == "assistant" for m in messages)
        return MockBackend(faults=["ok" if told else "reinterpret"]).complete(messages, **kw)


def test_exp_a_strict_check_exposes_leaks_and_error_message_effect(tmp_path: Path) -> None:
    rows = [r for r in load()["sequences"] if r["n"] >= 2 and r["glosses"][0][0] != "chào"][:5]
    p = A.run(MOCK, guard_backend(MOCK, True, "x"), rows, 1, tmp_path / "x_MOCK_raw.jsonl", 999, LLMClient(Scripted(), MOCK))
    c = {(x["level"], x["condition"]): x for x in p["cells"]}
    for cond in A.CONDITIONS:                                       # mức format: câu sai ý lọt qua, không retry
        assert c[("format", cond)]["leaked"]["rate"] == 1 and c[("format", cond)]["valid_strict"]["rate"] == 0
        assert c[("format+semantic", cond)]["leaked"]["rate"] == 0
    s = {k[1]: v for k, v in c.items() if k[0] == "format+semantic"}
    assert s["retry3"]["valid_strict"]["rate"] == 0 and s["retry3"]["mean_attempts"] == 4
    assert s["retry3_err"]["valid_strict"]["rate"] == 1 and s["retry3_err"]["mean_attempts"] == 2
    pair = next(r for r in p["pairs"] if r["level"] == "format+semantic" and r["b"] == "retry3_err")
    assert (pair["only_a"], pair["only_b"]) == (0, 5)


def test_exp_a_budget_stop_then_resume(tmp_path: Path) -> None:
    args = ["--allow-mock", "--out", str(tmp_path), "--limit", "4"]
    assert A.main([*args, "--max-calls", "10"]) == 2
    raw = next(tmp_path.glob("*_raw.jsonl"))
    assert len(read_jsonl(raw)) == 10
    assert A.main([*args, "--resume", str(raw)]) == 0
    rows = read_jsonl(raw)
    assert len(rows) == 32 == len({(r["id"], r["condition"], r["level"]) for r in rows})


# ---- B --------------------------------------------------------------------------------------------------------------
def test_exp_b_injection_is_seeded_nested_and_detectable() -> None:
    from backend.vocab import load_vocab

    assert not set(B.UNKNOWN) & set(load_vocab().labels)
    rows = load()["sequences"]
    n = {p: 0 for p in B.RATES}
    for r in rows:
        prev: list[str] = []
        for p in B.RATES:
            cands, faults = B.inject(r, p, 0)
            assert repr(B.inject(r, p, 0)[0]) == repr(cands)
            assert not Counter(prev) - Counter(faults)              # tỷ lệ cao chứa lỗi của tỷ lệ thấp
            v = GlossValidator()
            assert sum(v.check(dict(c)) is None for c in cands) == len(faults)      # mọi lỗi bơm đều bị cổng bắt
            prev = faults
            n[p] += len(faults)
    total = sum(r["n"] for r in rows)
    assert n[0.0] == 0 and all(abs(n[p] / total - p) < 0.04 for p in B.RATES)


def test_exp_b_outcome() -> None:
    def res(gl: list[Any], conf: float = 0.9) -> Any:
        return SimpleNamespace(translation=SimpleNamespace(glosses=gl, confidence=conf))

    assert B.outcome(["a", "b"], res(["a", "b"]), None)["exact"]
    o = B.outcome(["a", "b"], res(["a"]), None)
    assert not o["dirty"] and not o["exact"] and o["matched"] == 1     # thiếu gloss: không đúng hoàn toàn, nhưng không bẩn
    assert B.outcome(["a", "b"], res(["a", "x"]), None)["alien"]
    assert B.outcome(["a", "b"], res(["a", "b"], math.nan), None)["dirty"]
    assert B.outcome(["a"], None, "TypeError")["dirty"] and B.outcome(["a"], None, None)["no_sentence"]


def test_exp_b_gloss_part_on_vs_off(tmp_path: Path) -> None:
    assert B.main(["--allow-mock", "--out", str(tmp_path), "--part", "gloss", "--repeats", "1"]) == 0
    g = latest(tmp_path, B.NAME)["gloss"]
    cell = {(c["rate"], c["mode"]): c for c in g["cells"]}
    assert cell[(0.0, "on")]["exact"]["rate"] == cell[(0.0, "off")]["exact"]["rate"] == 1       # không lỗi: như nhau
    for p in B.RATES[1:]:
        assert cell[(p, "on")]["dirty"]["k"] == 0 < cell[(p, "off")]["dirty"]["k"]
    f = {(x["fault"], x["mode"]): x for x in g["by_fault"]}
    assert f[("window_order", "off")]["exact"] > f[("window_order", "on")]["exact"]             # cái giá của xác thực


def test_exp_b_keypoint_faults() -> None:
    from backend.keypoints.normalize import join_raw, split_raw
    from backend.keypoints.validator import KeypointValidator
    from tests.conftest import make_parts

    raw = join_raw(make_parts())
    v = KeypointValidator()
    assert v.check(split_raw(raw), 0) is not None
    for f in B.KP_FAULTS:
        ok = v.check(split_raw(B.corrupt_frame(raw, f)), 1) is not None
        assert ok == (f == "shifted_hand"), f                       # chỉ shifted_hand là cổng không thể thấy
    plans = [B.fault_plan(1500, p, 3) for p in B.KP_RATES]
    assert [len(x) for x in plans] == [0, 150, 450, 750]
    assert all(a.items() <= b.items() for a, b in zip(plans, plans[1:])) and plans[3] == B.fault_plan(1500, 0.5, 3)


def test_exp_b_keypoint_loop_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import training.latency
    from backend.keypoints.normalize import join_raw
    from tests.conftest import make_parts
    from tests.test_live import FakePredictor

    raw = np.stack([join_raw(make_parts(seed=i)) for i in range(200)])
    monkeypatch.setattr(training.latency, "build_stream",
                        lambda *a, **k: (raw, np.arange(200) * 50.0, [(0, 100.0, 5000.0), (1, 5000.0, 9900.0)], 4 / 3))
    k = B.run_keypoint(1, Path("khong-dung"), clips=[SimpleNamespace(gloss="chào")], predictor=FakePredictor())
    c = {(x["rate"], x["mode"]): x for x in k["cells"]}
    assert len(c) == 8 and c[(0.5, "on")]["caught_frames"] > 0 == c[(0.0, "on")]["caught_frames"]
    assert 0 < c[(0.5, "on")]["faulty_frames"] <= 105


# ---- C --------------------------------------------------------------------------------------------------------------
def test_exp_b_missing_bundle_stops_before_any_llm_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(B, "run_gloss", lambda *a, **k: pytest.fail("không được gọi LLM khi thiếu gói nhận dạng"))
    out = tmp_path / "out"
    code = B.main(["--allow-mock", "--limit", "2", "--out", str(out), "--bundle", str(tmp_path / "khong_co_goi")])
    assert code == 2 and "--part gloss" in capsys.readouterr().err
    assert not out.exists() or not list(out.iterdir())


def test_exp_c_missing_inputs_stops_before_any_work(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                    capsys: pytest.CaptureFixture[str]) -> None:
    s = Settings(_env_file=None, mock_llm=True, live_bundle=tmp_path / "khong_co_goi")    # type: ignore[call-arg]
    monkeypatch.setattr(C, "get_settings", lambda: s)
    monkeypatch.setattr(C, "run", lambda *a, **k: pytest.fail("không được chạy MediaPipe/train/LLM khi thiếu gói"))
    code = C.main(["--allow-mock", "--only", "aa", "--rounds", "1", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 2 and "khong_co_goi" in err and "gd7_preflight" in err
    assert not (tmp_path / "out").exists()


def test_exp_c_stable_bundle_follows_live_bundle(tmp_path: Path) -> None:
    s = Settings(_env_file=None, live_bundle=tmp_path / "goi")                           # type: ignore[call-arg]
    assert C.stable_bundle(s) == tmp_path / "goi"
    assert C.stable_bundle(MOCK).name == "lstm-voc3-bootstrap-20261207-1328"


def test_exp_c_rejects_calibration_seeds(tmp_path: Path) -> None:
    for seed in (0, 1, 112, 999):
        with pytest.raises(SystemExit, match="hiệu chỉnh"):
            C.main(["--allow-mock", "--seed-base", str(seed), "--out", str(tmp_path)])
    C.check_seed(C.SEED_BASE)


def test_exp_c_plan_covers_all_scenarios_and_real_mode_uses_50_percent() -> None:
    from tools.canary_drills import SCENARIOS

    keys = [s.key for s in SCENARIOS]
    assert keys == ["aa", "weak_model", "prompt_noex", "schema_broken", "latency"]
    p = C.plan(keys, 3, C.REAL, True)
    assert p["canary_percent"] == 50 and 0 < p["calls_expected_est"] < p["calls_upper_est"]


# ---- báo cáo -------------------------------------------------------------------------------------------------------
def test_templates_are_blank_and_report_refuses_mock(tmp_path: Path) -> None:
    files = report.write_template(tmp_path / "t")
    md = files[0].read_text(encoding="utf-8")
    assert all(f.exists() for f in files) and "Chưa có kết quả nào" in md
    for line in md.splitlines():
        if line.startswith("| format"):
            assert not line.rstrip("| ").split("|")[-1].strip().rstrip("%").replace(".", "").isdigit()
    A.main(["--allow-mock", "--out", str(tmp_path), "--limit", "3"])
    jp = next(tmp_path.glob("exp_a_retry_*_MOCK.json"))
    with pytest.raises(MockNotAllowed):
        report.main(["--a", str(jp), "--out", str(tmp_path / "r")])
    with pytest.raises(SystemExit, match="docs/gd7"):
        report.main(["--a", str(jp), "--allow-mock"])
    assert report.main(["--a", str(jp), "--allow-mock", "--out", str(tmp_path / "r")]) == 0
    assert "KHÔNG phải" in (tmp_path / "r" / "results_MOCK.md").read_text(encoding="utf-8")
