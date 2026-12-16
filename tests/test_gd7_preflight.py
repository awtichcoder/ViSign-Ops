from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

from backend.config import ROOT
from backend.vocab import load_vocab
from tools import gd7_preflight as P

SECRET = "sk-day-la-khoa-gia-khong-duoc-in"


def settings(tmp: Path, **kw: Any) -> SimpleNamespace:
    base: dict[str, Any] = {"openai_base_url": "https://llm.example/v1", "openai_api_key": SecretStr(SECRET),
                            "openai_model": "m", "mock_llm": False, "llm_price_input_per_1m": 2.0, "llm_price_output_per_1m": 10.0,
                            "release_config_path": ROOT / "backend" / "resources" / "releases.toml",
                            "live_bundle": tmp / "bundle"}
    base.update(kw)
    return SimpleNamespace(**base)


def make_ready(tmp: Path) -> None:
    (tmp / ".env").write_text("MOCK_LLM=false\n", encoding="utf-8")
    (tmp / "bundle").mkdir()
    (tmp / "bundle" / "bundle.json").write_text("{}", encoding="utf-8")
    for e in load_vocab().with_qipedc:
        assert e.qipedc is not None
        d = tmp / "data" / "raw" / "qipedc" / e.slug
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{e.qipedc.id}.npy").write_bytes(b"")
        v = tmp / "data" / "external" / "qipedc" / "videos"
        v.mkdir(parents=True, exist_ok=True)
        (v / e.qipedc.filename).write_bytes(b"")


def test_ready_machine_passes_all(tmp_path: Path) -> None:
    make_ready(tmp_path)
    rep = P.run(tmp_path, settings(tmp_path))
    assert rep.ok({"a", "b", "c"}), P.format_report(rep, {"a", "b", "c"})
    assert "Đủ điều kiện" in P.format_report(rep, {"a", "b", "c"})


def test_fresh_clone_fails_with_fixes(tmp_path: Path) -> None:
    rep = P.run(tmp_path, settings(tmp_path, mock_llm=True, openai_api_key=None, llm_price_input_per_1m=0.0,
                                   llm_price_output_per_1m=0.0))
    failed = {c.name for c in rep.checks if not c.ok}
    assert {".env", "Endpoint LLM", "MOCK_LLM", "Giá model", "Gói nhận dạng stable", "Keypoint QIPEDC", "Video QIPEDC"} <= failed
    assert all(c.fix for c in rep.checks if not c.ok)
    text = P.format_report(rep, {"a", "b", "c"})
    assert "OPENAI_API_KEY" in text and "Chưa đủ điều kiện" in text


def test_data_only_matters_for_b_and_c(tmp_path: Path) -> None:
    make_ready(tmp_path)
    for p in (tmp_path / "data").rglob("*.mp4"):
        p.unlink()
    rep = P.run(tmp_path, settings(tmp_path))
    assert rep.ok({"a"}) and rep.ok({"a", "b"})
    assert not rep.ok({"c"})


def test_never_prints_secret(tmp_path: Path) -> None:
    make_ready(tmp_path)
    for mock in (True, False):
        rep = P.run(tmp_path, settings(tmp_path, mock_llm=mock))
        text = P.format_report(rep, {"a", "b", "c"})
        assert SECRET not in text and "llm.example" not in text


def test_python_and_modules() -> None:
    rep = P.Report()
    P.check_python(rep, (3, 10, 9))
    P.check_python(rep, (3, 11, 0))
    assert [c.ok for c in rep.checks] == [False, True]
    rep = P.Report()
    P.check_modules(rep, find=lambda m: None if m == "torch" else object())
    assert not rep.checks[0].ok and "torch" in rep.checks[0].detail
    assert rep.checks[0].fix == "pip install -r training/requirements.txt"


def test_parse_for() -> None:
    assert P.parse_for("all") == {"a", "b", "c"}
    assert P.parse_for("A, b") == {"a", "b"}
    with pytest.raises(argparse.ArgumentTypeError):
        P.parse_for("d")


def test_price_from_env_or_table(tmp_path: Path) -> None:
    for kw, ok in (({}, True), ({"llm_price_input_per_1m": 0.0, "llm_price_output_per_1m": 0.0}, False),
                   ({"llm_price_input_per_1m": 0.0, "llm_price_output_per_1m": 0.0, "openai_model": "gpt-6.1-sol"}, True)):
        rep = P.Report()
        P.check_price(rep, settings(tmp_path, **kw))
        assert rep.checks[0].ok is ok, kw


def test_sequences_cover_v1_and_v2() -> None:
    rep = P.Report()
    P.check_sequences(rep)
    assert rep.checks[0].ok and rep.checks[0].detail == "v1, v2 khớp"
