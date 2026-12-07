"""Script thí nghiệm GĐ7 từ chối chạy với mock nếu không có --allow-mock, và đánh dấu kết quả mock."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.config import Settings
from experiments import exp_a_retry
from experiments.common import MockNotAllowed, guard_backend


def test_guard_refuses_mock_without_flag() -> None:
    with pytest.raises(MockNotAllowed, match="--allow-mock"):
        guard_backend(Settings(_env_file=None, mock_llm=True), allow_mock=False, experiment="x")  # type: ignore[call-arg]


def test_guard_labels_real_and_mock() -> None:
    real = guard_backend(Settings(_env_file=None, mock_llm=False, openai_model="m-x"), False, "x")  # type: ignore[call-arg]
    assert real["llm_backend"] == "real" and real["model"] == "m-x" and real["warning"] is None
    mock = guard_backend(Settings(_env_file=None, mock_llm=True), True, "x")  # type: ignore[call-arg]
    assert mock["llm_backend"] == "mock" and mock["allow_mock"] and "KHÔNG phải" in mock["warning"]


def test_exp_a_refuses_then_runs_marked_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(exp_a_retry, "get_settings", lambda: Settings(_env_file=None, mock_llm=True))  # type: ignore[call-arg]
    with pytest.raises(MockNotAllowed):
        exp_a_retry.main(["--out", str(tmp_path), "--n", "3"])
    assert not list(tmp_path.iterdir())
    exp_a_retry.main(["--allow-mock", "--out", str(tmp_path), "--n", "6", "--faults", "bad_json,reinterpret,ok"])
    jp = next(tmp_path.glob("exp_a_retry_*_MOCK.json"))
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["meta"]["llm_backend"] == "mock" and data["meta"]["allow_mock"] is True
    md = jp.with_suffix(".md").read_text(encoding="utf-8")
    assert "CẢNH BÁO" in md and "llm_backend: `mock`" in md
    c = data["conditions"]
    assert c["no_retry"]["valid_rate"] < c["retry3_err"]["valid_rate"] == 1.0     # retry cứu được lỗi
    log = [json.loads(x) for x in jp.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()]
    assert log and all(r["llm_backend"] == "mock" and r["category"] in ("format", "semantic") for r in log)
