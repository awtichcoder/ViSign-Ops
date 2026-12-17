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
from backend.llm.client import LLMClient, LLMError, LLMResult
from backend.llm.mock import MockBackend
from backend.recognition.validator import GlossValidator
from experiments import estimate, report
from experiments import exp_a_retry as A
from experiments import exp_b_tool_validation as B
from experiments import exp_c_canary as C
from experiments.common import (
    GuardedClient,
    MockNotAllowed,
    RunFiles,
    StopExperiment,
    guard_backend,
    guard_budget,
    holm,
    mcnemar_p,
    read_jsonl,
    rpm_of,
    wilson,
)
from experiments.gloss_sequences import load

MOCK = Settings(_env_file=None, mock_llm=True, openai_model="gpt-6.1-sol")                  # type: ignore[call-arg]
PRICED = MOCK.model_copy(update={"llm_price_input_per_1m": 2.0, "llm_price_output_per_1m": 10.0})
MSGS = [{"role": "user", "content": "chào:0.9|bạn:0.9"}]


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


class Clock:
    """Đồng hồ giả: sleep làm thời gian trôi, không chờ thật."""

    def __init__(self) -> None:
        self.t, self.slept = 0.0, []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def guarded(backend: Any, settings: Settings = MOCK, **kw: Any) -> GuardedClient:
    clock = kw.pop("clock", None) or Clock()
    return GuardedClient(LLMClient(backend, settings), kw.pop("max_calls", 999), sleep=clock.sleep, clock=clock, **kw)


def test_call_limit() -> None:
    g = guarded(MockBackend(), max_calls=2)
    g.complete(MSGS), g.complete(MSGS)
    with pytest.raises(StopExperiment, match="hạn mức"):
        g.complete(MSGS)
    assert g.calls == 2 and g.backend_kind == "mock"
    live = guarded(MockBackend(), max_calls=0, raise_on_stop=False)     # trong máy chủ live: không ném StopExperiment
    with pytest.raises(LLMError):
        live.complete(MSGS)
    assert live.stopped


def test_budget_is_never_exceeded_and_spans_resumed_segments(tmp_path: Path) -> None:
    ledger = tmp_path / "l.jsonl"
    s = PRICED.model_copy(update={"llm_max_tokens": 1000})              # chỗ giữ trước mỗi lần gọi: ~0,01 USD
    g = guarded(MockBackend(), s, budget_usd=0.012, ledger=ledger)
    with pytest.raises(StopExperiment, match="ngân sách"):
        for _ in range(10_000):
            g.complete(MSGS)
    assert 0 < g.spent_total <= 0.012 and g.calls == len(read_jsonl(ledger)) > 1
    again = guarded(MockBackend(), s, budget_usd=0.012, ledger=ledger)  # chạy tiếp với cùng ngân sách: vẫn tính phần đã chi
    assert again.spent_total == pytest.approx(g.spent_total)
    with pytest.raises(StopExperiment, match="ngân sách"):
        again.complete(MSGS)
    more = guarded(MockBackend(), s, budget_usd=0.05, ledger=ledger)
    more.complete(MSGS)
    row = read_jsonl(ledger)[-1]
    assert "chào" not in json.dumps(row, ensure_ascii=False) and row["cost"] > 0         # sổ không có nội dung


def test_budget_holds_under_parallel_calls(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    s = PRICED.model_copy(update={"llm_max_tokens": 1000})

    class Pricey(MockBackend):                                          # lần nào cũng tốn trọn giới hạn đầu ra
        def complete(self, messages: Any, **kw: Any) -> Any:
            return LLMResult(**{**super().complete(messages, **kw).__dict__, "output_tokens": 1000})

    g = guarded(Pricey(), s, budget_usd=0.055, raise_on_stop=False, ledger=tmp_path / "l.jsonl")

    def one(_: int) -> bool:
        try:
            g.complete(MSGS)
            return True
        except LLMError:
            return False

    with ThreadPoolExecutor(8) as pool:
        ok = sum(pool.map(one, range(40)))
    assert 1 <= ok <= 5 and g.spent_total <= 0.055


def test_rate_limit_spaces_calls_and_waiting_is_counted() -> None:
    clock = Clock()
    g = guarded(MockBackend(), rpm=30, clock=clock)
    for _ in range(4):
        g.complete(MSGS)
    assert clock.t == pytest.approx(6.0) and g.waited_s == pytest.approx(6.0)       # 30 lần/phút = cách nhau 2 s
    ns = SimpleNamespace(rpm=None, real_rpm=60)
    assert rpm_of(MOCK, ns) == 0 and rpm_of(MOCK.model_copy(update={"mock_llm": False}), ns) == 60        # type: ignore[arg-type]


def test_transient_errors_are_waited_out_permanent_ones_stop() -> None:
    clock = Clock()
    g = guarded(MockBackend(faults=["api_error", "api_error", "ok"]), clock=clock)          # 500: tạm thời
    assert g.complete(MSGS).text and clock.slept == [5.0, 20.0] and g.transient_errors == 2
    with pytest.raises(StopExperiment, match="sau 5 lần thử"):
        guarded(MockBackend(faults=["api_error"])).complete(MSGS)

    class Denied(MockBackend):
        def complete(self, messages: Any, **kw: Any) -> Any:
            raise LLMError("http", "khóa sai", 401)

    clock = Clock()
    with pytest.raises(StopExperiment, match="từ chối"):
        guarded(Denied(), clock=clock).complete(MSGS)
    assert not clock.slept
    live = guarded(MockBackend(faults=["api_error"]), raise_on_stop=False, max_errors=3)    # lưu lượng live: không chờ
    for _ in range(3):
        with pytest.raises(LLMError):
            live.complete(MSGS)
    assert "liên tiếp" in str(live.stopped)


def test_repeated_truncation_stops() -> None:
    class Cut(MockBackend):
        def complete(self, messages: Any, **kw: Any) -> Any:
            return LLMResult(**{**super().complete(messages, **kw).__dict__, "truncated": True, "text": ""})

    g = guarded(Cut())
    with pytest.raises(StopExperiment, match="LLM_MAX_TOKENS"):
        for _ in range(10):
            g.complete(MSGS)
    assert g.calls == 5


def test_run_files_resume_only_the_same_unfinished_run(tmp_path: Path) -> None:
    meta = lambda: guard_backend(MOCK, True, "exp_x")  # noqa: E731
    a = RunFiles(tmp_path, meta(), {"seed": 1})
    a.finish(False, "hết ngân sách")
    assert not RunFiles(tmp_path, meta(), {"seed": 2}).resumed          # cấu hình khác: không trộn
    b = RunFiles(tmp_path, meta(), {"seed": 1})
    assert b.resumed and b.raw == a.raw
    assert not RunFiles(tmp_path, meta(), {"seed": 1}, fresh=True).resumed
    for p in tmp_path.glob("*_state.json"):
        st = json.loads(p.read_text(encoding="utf-8"))
        p.write_text(json.dumps({**st, "complete": True}), encoding="utf-8")
    assert not RunFiles(tmp_path, meta(), {"seed": 1}).resumed          # đã xong: lần sau là lần chạy mới


def test_real_run_needs_budget_and_price() -> None:
    real = MOCK.model_copy(update={"mock_llm": False})
    with pytest.raises(SystemExit, match="--budget-usd"):
        guard_budget(real, None, "x")
    guard_budget(real, 1.0, "x")
    guard_budget(MOCK, None, "x")
    with pytest.raises(SystemExit, match="Chưa có giá"):
        guard_budget(real.model_copy(update={"openai_model": "model-la"}), 1.0, "x")


def test_estimate_uses_price_table_and_measured_tokens(tmp_path: Path) -> None:
    p = {"calls_min": 100, "calls_expected": 100, "calls_max": 400}
    e = estimate.cost(MOCK, p)
    assert list(e) == ["thấp", "dự kiến", "xấu nhất"]
    assert e["dự kiến"]["usd"] == pytest.approx((100 * 332 * 2 + 100 * 350 * 10) / 1e6)
    assert e["xấu nhất"]["tokens_out"] == 400 * 2000                    # LLM_MAX_TOKENS 150 quá nhỏ cho model suy luận: dùng mức đề nghị
    led = tmp_path / "l.jsonl"
    led.write_text("\n".join(json.dumps({"error": x, "tokens_in": 300, "tokens_out": 90, "reasoning": 40, "ms": 2000}) for x in (None, None, "http 500")),
                   encoding="utf-8")
    m = estimate.measured_tokens([led])
    assert m["n"] == 2 and estimate.cost(MOCK, p, m)["theo số đo"]["usd"] == pytest.approx((100 * 300 * 2 + 100 * 90 * 10) / 1e6)
    md = estimate.markdown(MOCK)
    assert "| A |" in md and "| C |" in md and "giả định" in md.lower()


def test_statistics() -> None:
    lo, hi = wilson(8, 10)                                         # type: ignore[misc]
    assert (round(lo, 3), round(hi, 3)) == (0.490, 0.943)
    assert wilson(0, 10)[0] == 0 and wilson(0, 0) is None          # type: ignore[index]
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06]) and holm([0.5, 0.9]) == [1.0, 1.0]
    assert mcnemar_p(0, 0) == 1 and round(mcnemar_p(0, 6), 5) == 0.03125 and mcnemar_p(5, 5) == 1


# ---- A --------------------------------------------------------------------------------------------------------------
def test_exp_a_conditions_match_the_spec() -> None:
    assert A.CONDITIONS == {"no_retry": (0, False), "retry1": (1, False), "retry3": (3, False), "retry3_err": (3, True)}
    assert A.LEVELS == ("format", "format+semantic")
    rows = [r for r in load()["sequences"] if r["n"] >= 2]
    js = A.jobs(rows, 1)
    assert js == A.jobs(rows, 1) and len(js) == len(set(js)) == 108 * 8
    assert A.plan(rows, 1)["calls_min"] == 864 and A.plan(rows, 1)["calls_max"] == 108 * 2 * 11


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
    p = A.run(MOCK, rows, 1, RunFiles(tmp_path, guard_backend(MOCK, True, "x"), {}), guarded(Scripted()))
    c = {(x["level"], x["condition"]): x for x in p["cells"]}
    for cond in A.CONDITIONS:                                       # mức format: câu sai ý lọt qua, không retry
        assert c[("format", cond)]["leaked"]["rate"] == 1 and c[("format", cond)]["valid_strict"]["rate"] == 0
        assert c[("format+semantic", cond)]["leaked"]["rate"] == 0
    s = {k[1]: v for k, v in c.items() if k[0] == "format+semantic"}
    assert s["retry3"]["valid_strict"]["rate"] == 0 and s["retry3"]["mean_attempts"] == 4
    assert s["retry3_err"]["valid_strict"]["rate"] == 1 and s["retry3_err"]["mean_attempts"] == 2
    pair = next(r for r in p["pairs"] if r["level"] == "format+semantic" and r["b"] == "retry3_err")
    assert (pair["only_a"], pair["only_b"]) == (0, 5)


def test_exp_a_stop_then_same_command_continues(tmp_path: Path) -> None:
    args = ["--allow-mock", "--out", str(tmp_path), "--limit", "4"]
    assert A.main([*args, "--max-calls", "10"]) == 2
    raw = next(tmp_path.glob("*_raw.jsonl"))
    assert len(read_jsonl(raw)) == 10
    assert A.main(args) == 0                                            # cùng lệnh: tự chạy tiếp
    rows = read_jsonl(raw)
    assert len(rows) == 32 == len({(r["id"], r["condition"], r["level"]) for r in rows}) and len(list(tmp_path.glob("*_raw.jsonl"))) == 1
    d = latest(tmp_path, A.NAME)
    assert d["complete"] and d["spending"]["calls"] == 32
    assert A.main(args) == 0 and len(list(tmp_path.glob("*_raw.jsonl"))) == 2            # đã xong: lần sau là lần chạy mới


def test_exp_a_pilot_uses_sentences_outside_every_evaluation_set(tmp_path: Path) -> None:
    from backend.release import load_release_config
    from experiments.gloss_sequences import GATE_PATH

    assert A.main(["--allow-mock", "--pilot", "--out", str(tmp_path)]) == 0
    ids = {r["id"] for r in read_jsonl(next(tmp_path.glob("*_raw.jsonl")))}
    n = load_release_config(MOCK.release_config_path).gate.first_pass_n
    used = {r["id"] for r in load()["sequences"]} | {r["id"] for r in load(GATE_PATH)["sequences"][:n]}
    assert len(ids) == A.PILOT_N and not ids & used
    with pytest.raises(SystemExit, match="--pilot"):
        report.main(["--a", str(next(tmp_path.glob("*_MOCK.json"))), "--allow-mock", "--out", str(tmp_path / "r")])


# ---- B --------------------------------------------------------------------------------------------------------------
def test_exp_b_gloss_injection_is_seeded_nested_and_detectable() -> None:
    from backend.vocab import load_vocab

    assert not set(B.UNKNOWN) & set(load_vocab().labels)
    rows = load()["sequences"]
    n, seen = dict.fromkeys(B.RATES, 0), Counter()
    for r in rows:
        prev: list[str] = []
        for p in B.RATES:
            cands, faults = B.inject(r, p, 0, 1)
            assert repr(B.inject(r, p, 0, 1)[0]) == repr(cands)
            assert not Counter(prev) - Counter(faults)              # tỷ lệ cao chứa lỗi của tỷ lệ thấp
            v = GlossValidator()
            assert sum(v.check(dict(c)) is None for c in cands) == len(faults)      # mọi lỗi bơm đều bị cổng bắt
            prev = faults
            n[p] += len(faults)
            seen.update(faults)
    total = sum(r["n"] for r in rows)
    assert B.RATES == (0.0, 0.05, 0.20) and n[0.0] == 0 and all(abs(n[p] / total - p) < 0.04 for p in B.RATES)
    assert set(seen) == set(B.GLOSS_FAULTS) == {"unknown_gloss", "conf_out_of_range", "window_inverted"}


def test_exp_b_mock_never_touches_evaluation_seeds() -> None:
    assert not set(B.SEEDS["mock"].values()) & set(B.SEEDS["real"].values())


def test_exp_b_outcome() -> None:
    def res(gl: list[Any], conf: float = 0.9, **kw: Any) -> dict[str, Any]:
        return {"crash": None, "glosses": gl, "confidence": conf, "errors": [], "source": "llm", **kw}

    o = B.outcome(["a", "b"], res(["a", "b"]))
    assert not any(o[m] for m in B.METRICS)
    o = B.outcome(["a", "b"], res(["a"]))
    assert o["wrong"] and not o["dirty"] and o["matched"] == 1          # thiếu gloss: câu sai, nhưng không có gì bẩn lọt ra
    assert B.outcome(["a", "b"], res(["a", "x"]))["dirty"]
    assert B.outcome(["a", "b"], res(["a", "b"], math.nan))["dirty"] and B.outcome(["a"], res(["a"], 1.7))["dirty"]
    o = B.outcome(["a"], res([], None, crash="TypeError"))              # type: ignore[arg-type]
    assert o["crash"] and o["compose_error"] and o["dirty"]
    assert B.outcome(["a"], None)["no_sentence"] and B.outcome(["a"], None)["wrong"]
    assert B.outcome(["a"], res(["a"], errors=["json_invalid"], source="fallback"))["fallback"]


def test_exp_b_gloss_part_on_vs_off_and_resume(tmp_path: Path) -> None:
    args = ["--allow-mock", "--out", str(tmp_path), "--part", "gloss", "--repeats", "1"]
    assert B.main([*args, "--max-calls", "30"]) == 2
    raw = next(tmp_path.glob("*_raw.jsonl"))
    half = len(read_jsonl(raw))
    assert B.main(args) == 0
    d = latest(tmp_path, B.NAME)
    keys = [r["key"] for r in read_jsonl(raw)]
    assert 0 < half < len(keys) == len(set(keys))                       # câu đã ghép trước khi dừng không bị gọi lại
    g = d["gloss"]
    cell = {(c["rate"], c["mode"]): c for c in g["cells"]}
    assert cell[(0.0, "on")]["wrong"]["k"] == cell[(0.0, "off")]["wrong"]["k"] == 0         # điều kiện thường: như nhau
    for p in B.RATES[1:]:
        assert cell[(p, "on")]["dirty"]["k"] == 0 < cell[(p, "off")]["dirty"]["k"]
        assert cell[(p, "on")]["fallback"]["k"] == 0 < cell[(p, "off")]["fallback"]["k"]
    f = {(x["fault"], x["mode"]): x for x in g["by_fault"]}
    assert f[("window_inverted", "off")]["wrong"] == 0 < f[("window_inverted", "on")]["wrong"]        # cái giá của xác thực


def test_exp_b_keypoint_faults_and_what_the_gate_sees() -> None:
    from backend.keypoints.validator import KeypointValidator
    from tests.conftest import make_parts

    parts = make_parts()

    def seen(fault: str, seed: int, enabled: bool = True) -> tuple[bool, str | None]:
        v = KeypointValidator(enabled=enabled, check_order=True)
        assert v.check(parts, 10_000) is not None
        bad, t = B.corrupt_parts(parts, 10_040, fault, np.random.default_rng(seed))         # type: ignore[misc]
        return v.check(bad, t) is not None, v.last_error

    for f in ("wrong_dim", "nan", "ts_backward"):
        assert not any(seen(f, s)[0] for s in range(6)), f
    assert seen("ts_backward", 0)[1] == "timestamp_order"
    assert {seen("out_of_frame", s)[0] for s in range(30)} <= {True, False}        # văng gần có thể còn trong giới hạn của schema
    assert seen("ts_backward", 0, enabled=False)[0]                     # tắt xác thực: mốc lùi đi thẳng vào bộ nhận dạng
    plans = [B.fault_plan(1500, p, 3) for p in B.RATES]
    assert [len(x) for x in plans] == [0, 75, 300]
    assert all(a.items() <= b.items() for a, b in zip(plans, plans[1:])) and plans[2] == B.fault_plan(1500, 0.2, 3)
    assert B.sentence_bounds(16) == [(0, 2), (2, 5), (5, 9), (9, 14), (14, 16)]


def test_exp_b_keypoint_loop_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import training.latency
    from backend.keypoints.normalize import join_raw
    from tests.conftest import make_parts
    from tests.test_live import FakePredictor

    raw = np.stack([join_raw(make_parts(seed=i)) for i in range(600)])
    signs = [(i % 3, i * 5000.0 + 100, i * 5000.0 + 4900) for i in range(6)]
    monkeypatch.setattr(training.latency, "build_stream", lambda *a, **k: (raw, np.arange(600) * 50.0, signs, 4 / 3))
    files = RunFiles(tmp_path, guard_backend(MOCK, True, B.NAME), {})
    p = B.run(MOCK, [], 1, 1, "keypoint", B.SEEDS["mock"], files, guarded(MockBackend()), FakePredictor(),
              [SimpleNamespace(gloss="chào")])
    c = {(x["rate"], x["mode"]): x for x in p["keypoint"]["recognition"]}
    assert p["complete"] and len(c) == 6 and c[(0.2, "on")]["caught_frames"] > 0 == c[(0.0, "on")]["caught_frames"]
    assert c[(0.2, "off")]["frame_crashes"] > 0 == c[(0.2, "on")]["frame_crashes"]          # bật: không frame nào ném lỗi
    assert len(p["keypoint"]["cells"]) == 6 and p["keypoint"]["cells"][0]["n"] == 2
    assert report.markdown_b(p)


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
    C.check_seed(C.SEED_BASE), C.check_seed(C.PILOT_SEED_BASE)
    assert abs(C.PILOT_SEED_BASE - C.SEED_BASE) > 100                   # mock không đụng seed đánh giá


def _c_row(canary: int, stable: int, secs: float, **kw: object) -> dict:
    side = lambda n, f: {"sessions": n, "frames": f}        # noqa: E731
    return {"rolled_back": True, "canary_percent": 50.0, "parallel": 8, "seconds_to_rollback": secs, "violated": ["first_pass"],
            "llm_backend": "mock", "sentences_seen": {"canary": {"llm": canary}, "stable": {"llm": stable}},
            "metrics_at_rollback": {"canary": side(11, 3000), "stable": side(11, 3000)}, **kw}


def test_exp_c_conversion_to_10_percent_is_an_estimate() -> None:
    e = C.at_percent(_c_row(21, 29, 70.0))
    # mỗi luồng 0,089 câu/s: 21 câu cần 235 s phiên canary; 10% của 8 luồng -> khoảng 290 s
    assert 220 < e["seconds"] < 330 and e["seconds_lo"] < e["seconds"] < e["seconds_hi"]
    assert 3 <= e["sessions_lo"] <= e["sessions"] <= e["sessions_hi"]
    # canary đã thừa câu vì phải chờ stable: ở 10% chỉ cần mức tối thiểu, không phải 46 câu
    assert C.at_percent(_c_row(46, 20, 92.0))["seconds"] < 0.6 * C.at_percent(_c_row(46, 40, 92.0 * 86 / 66))["seconds"]
    assert C.at_percent({**_c_row(21, 29, 70.0), "rolled_back": False}) is None


def test_exp_c_min_sentences_match_the_release_config() -> None:
    from backend.config import get_settings
    from backend.release import load_release_config

    th = load_release_config(get_settings().release_config_path).rollback
    for backend in ("mock", "real"):
        t = th.for_backend(backend)
        assert t.min_llm_sentences == t.min_sentences_latency == C.MIN_SENTENCES[backend]


def test_exp_c_plan_covers_all_scenarios_and_real_mode_uses_50_percent() -> None:
    from tools.canary_drills import SCENARIOS

    keys = [s.key for s in SCENARIOS]
    assert keys == ["aa", "weak_model", "prompt_noex", "schema_broken", "latency"]
    p = C.plan(keys, 3, C.REAL, True)
    assert p["canary_percent"] == 50 and 0 < p["calls_expected"] < p["calls_max"] and p["gate_calls"] == 4 * 300 + 25 * 5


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
