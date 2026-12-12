"""GĐ6: phiên bản, router canary theo phiên, ngưỡng rollback, rollback tự động/thủ công, nhãn phiên bản trong trace."""

from __future__ import annotations

import json
import secrets
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from backend.config import ROOT, Settings
from backend.live.server import HEADER, create_app
from backend.observability.tracing import Telemetry
from backend.recognition.bundle import StreamParams
from backend.release import ReleaseManager, Version, bucket, build_release, load_release_config
from backend.release.config import ReleaseConfig
from backend.release.judge import compare
from tests.test_live import FakeExtractor, FakePredictor, jpeg, live_settings, mock_composer


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def cfg(percent: float = 10.0, canary: dict[str, Any] | None = None, **rollback: Any) -> ReleaseConfig:
    return ReleaseConfig.model_validate({
        "router": {"canary_percent": percent},
        "versions": {"stable": {"bundle": "a", "prompt": "v1", "schema": "v1"},
                     "canary": canary or {"bundle": "b", "prompt": "v1", "schema": "v1"}},
        "rollback": rollback})


def fake_version(name: str, model: str) -> Version:
    pred = SimpleNamespace(config=SimpleNamespace(version=model))
    comp = SimpleNamespace(prompt_version="v1", schema_version="v1")
    spec = cfg().versions[name]  # type: ignore[index]
    return Version(name, spec, pred, comp)  # type: ignore[arg-type]


def manager(tmp_path: Path, c: ReleaseConfig | None = None, clock: Clock | None = None) -> ReleaseManager:
    return ReleaseManager(c or cfg(), {"stable": fake_version("stable", "m1"), "canary": fake_version("canary", "m2")},
                          tmp_path / "state.json", tmp_path / "rollbacks.jsonl", clock=clock or Clock())


def feed(m: ReleaseManager, name: str, *, sessions: int = 3, llm: int = 25, first_fail: int = 0, errors: int = 0,
         frames: int = 300, frame_ms: float = 100.0, sentence_ms: float = 50.0, glosses: int = 0) -> None:
    """Đưa số liệu giả cho một phiên bản (không đi qua router)."""
    sids = [secrets.token_hex(4) for _ in range(sessions)]
    for sid in sids:
        m.stats[name].session(sid, m.clock())
    sids = sids or [""]
    for i in range(llm):
        res = SimpleNamespace(source="fallback" if i < errors else "llm",
                              first_pass_ok=not (i < first_fail), retries=1 if i < first_fail else 0)
        m.observe_sentence(name, res, sentence_ms, sids[i % len(sids)])
    for i in range(frames):
        m.observe_frame(name, frame_ms, sids[i % len(sids)])
    for i in range(glosses):
        m.observe_gloss(name, 0.9, sids[i % len(sids)])


# ---- cấu hình --------------------------------------------------------------------------------------------------
def test_release_config_file_has_stable_and_thresholds() -> None:
    c = load_release_config(ROOT / "backend" / "resources" / "releases.toml")
    assert c.versions["stable"].prompt == "v1" and c.versions["stable"].schema_ == "v1"
    assert c.router.canary_percent == 10
    assert c.canary is None                                 # chưa có ứng viên: canary tắt
    r = c.rollback
    assert (r.first_pass_drop_pp, r.latency_p95_ratio, r.error_rate_ratio) == (10, 1.30, 2.0)
    assert r.min_llm_sentences > 0 and r.min_frames > 0 and r.min_sessions > 0


def test_unknown_prompt_or_schema_version_is_rejected(tmp_path: Path) -> None:
    s = live_settings(tmp_path)
    bad = cfg(canary={"bundle": "b", "prompt": "khong-co", "schema": "v1"})
    with pytest.raises(KeyError, match="prompt"):
        build_release(s, predictor=FakePredictor(), composer=mock_composer(s, tmp_path), cfg=bad,
                      loader=lambda p: FakePredictor())


# ---- router ---------------------------------------------------------------------------------------------------
def test_router_splits_by_session_about_ten_percent_and_is_sticky(tmp_path: Path) -> None:
    m = manager(tmp_path)
    ids = [secrets.token_hex(4) for _ in range(20000)]
    names = [m.assign(i).name for i in ids]
    share = names.count("canary") / len(names)
    assert 0.09 < share < 0.11
    assert all(m.assign(i).name == n for i, n in zip(ids[:500], names[:500]))   # cùng mã phiên -> cùng phiên bản
    assert all((bucket(i) < 10) == (n == "canary") for i, n in zip(ids, names))


def test_canary_percent_zero_and_hundred(tmp_path: Path) -> None:
    assert {manager(tmp_path / "a", cfg(0)).assign(secrets.token_hex(4)).name for _ in range(300)} == {"stable"}
    assert {manager(tmp_path / "b", cfg(100)).assign(secrets.token_hex(4)).name for _ in range(300)} == {"canary"}


# ---- từng ngưỡng ---------------------------------------------------------------------------------------------------
def _rolled(m: ReleaseManager) -> bool:
    m.check(force=True)
    return not m.canary_enabled


def test_rule_first_pass_drop_more_than_10_points(tmp_path: Path) -> None:
    m = manager(tmp_path / "a")
    feed(m, "stable")
    feed(m, "canary", first_fail=3)                         # 88%: giảm 12 điểm
    assert _rolled(m)
    rec = m.rollbacks[-1]
    assert rec["kind"] == "auto" and "first_pass" in rec["reason"]
    m2 = manager(tmp_path / "b")
    feed(m2, "stable")
    feed(m2, "canary", first_fail=2)                        # 92%: giảm 8 điểm -> giữ canary
    assert not _rolled(m2)


def test_rule_latency_p95_more_than_30_percent(tmp_path: Path) -> None:
    m = manager(tmp_path / "a")
    feed(m, "stable", frame_ms=100)
    feed(m, "canary", frame_ms=140)                         # +40%, +40 ms
    assert _rolled(m) and "latency_frame_p95" in m.rollbacks[-1]["reason"]
    m2 = manager(tmp_path / "b")
    feed(m2, "stable", frame_ms=100)
    feed(m2, "canary", frame_ms=125)                        # +25%
    assert not _rolled(m2)
    m3 = manager(tmp_path / "c")
    feed(m3, "stable", frame_ms=10)
    feed(m3, "canary", frame_ms=25)                         # +150% nhưng chỉ 15 ms: trong sai số đo
    assert not _rolled(m3)
    m4 = manager(tmp_path / "d")
    feed(m4, "stable", sentence_ms=200)
    feed(m4, "canary", sentence_ms=400)                     # độ trễ ghép câu
    assert _rolled(m4) and "latency_sentence_p95" in m4.rollbacks[-1]["reason"]


def _feed_sessions(m: ReleaseManager, name: str, p95s: list[float]) -> None:
    """Mỗi phiên 500 frame: 10% frame chậm ở mức p95 riêng của phiên (phiên bất thường >= 300 ms: 50%), còn
    lại 30 ms."""
    for p in p95s:
        sid = secrets.token_hex(4)
        m.stats[name].session(sid, m.clock())
        for i in range(500):
            m.observe_frame(name, p if i % (2 if p >= 300 else 10) == 0 else 30.0, sid)


def test_latency_rule_ignores_excess_within_session_noise(tmp_path: Path) -> None:
    """Lỗi thật gặp ở A/A vòng 1: vài nghìn frame nhưng chỉ ít phiên, một hai phiên gặp lúc CPU bận kéo p95 canary
    vượt 30%. Phần vượt nằm trong dao động giữa các phiên -> không rollback. Mọi phiên đều chậm -> rollback."""
    stable = [100.0, 110, 120, 130, 140, 150, 100, 110, 120, 130]
    m = manager(tmp_path / "a")
    _feed_sessions(m, "stable", stable)
    _feed_sessions(m, "canary", [110.0, 100, 120, 110, 130, 400])     # một phiên bất thường
    assert not _rolled(m)
    c = next(x for x in m.last_checks if x["rule"] == "latency_frame_p95")
    assert c["canary"] > c["limit"] and c["within_noise"] and not c["violated"]
    off = manager(tmp_path / "b", cfg(latency_confidence=0))          # tắt điều kiện sai số đo: rollback nhầm
    _feed_sessions(off, "stable", stable)
    _feed_sessions(off, "canary", [110.0, 100, 120, 110, 130, 400])
    assert _rolled(off)
    bad = manager(tmp_path / "c")
    _feed_sessions(bad, "stable", stable)
    _feed_sessions(bad, "canary", [230.0, 240, 250, 260, 240, 230])   # chậm thật ở mọi phiên
    assert _rolled(bad) and "latency_frame_p95" in bad.rollbacks[-1]["reason"]


def test_rule_error_rate_more_than_twice(tmp_path: Path) -> None:
    m = manager(tmp_path / "a")
    feed(m, "stable", llm=50, errors=2)                     # 4%
    feed(m, "canary", llm=50, errors=5)                     # 10% > 2 × 4%
    assert _rolled(m) and "error_rate" in m.rollbacks[-1]["reason"]
    m2 = manager(tmp_path / "b")
    feed(m2, "stable", llm=50, errors=2)
    feed(m2, "canary", llm=50, errors=4)                    # 8% = 2 × 4%: chưa vượt
    assert not _rolled(m2)
    m3 = manager(tmp_path / "c")
    feed(m3, "stable", llm=50, errors=0)                    # stable 0%: so với sàn 2% -> canary phải > 4%
    feed(m3, "canary", llm=50, errors=2)
    assert not _rolled(m3)
    feed(m3, "canary", llm=0, sessions=0, frames=0)
    m3.observe_sentence("canary", SimpleNamespace(source="fallback", first_pass_ok=False, retries=3), 10)
    assert _rolled(m3)                                      # 3/51 = 5,9% > 4%


def test_rule_gloss_rate_below_half_of_stable(tmp_path: Path) -> None:
    m = manager(tmp_path / "a")
    feed(m, "stable", frames=3000, glosses=60)              # 20 gloss / 1000 frame
    feed(m, "canary", frames=1500, llm=0, glosses=14)       # 9,3 / 1000: dưới 0,5 lần
    assert _rolled(m) and "gloss_rate" in m.rollbacks[-1]["reason"]
    m2 = manager(tmp_path / "b")
    feed(m2, "stable", frames=3000, glosses=60)
    feed(m2, "canary", frames=1500, llm=0, glosses=15)      # đúng 0,5 lần: chưa vi phạm
    assert not _rolled(m2)
    m3 = manager(tmp_path / "c")
    feed(m3, "stable", frames=3000, glosses=60)
    feed(m3, "canary", frames=1499, llm=0, glosses=0)       # im hẳn nhưng chưa đủ 1500 frame
    assert not _rolled(m3)
    m4 = manager(tmp_path / "d")
    feed(m4, "stable", frames=1500, glosses=0)              # không ai ký: stable cũng 0 gloss -> không kết luận
    feed(m4, "canary", frames=1500, glosses=0)
    assert not _rolled(m4)


def test_gloss_rate_rule_cannot_see_wrong_glosses(tmp_path: Path) -> None:
    """Giới hạn đã ghi trong docs/gd6: ra đủ gloss nhưng sai thì ngưỡng này im lặng, phải chặn ở cổng phát hành."""
    m = manager(tmp_path)
    feed(m, "stable", frames=3000, glosses=60)
    feed(m, "canary", frames=3000, glosses=60)              # máy chủ chỉ đếm, không biết đúng hay sai
    assert not _rolled(m)


def test_real_llm_needs_100_sentences_and_mock_keeps_20(tmp_path: Path) -> None:
    r = load_release_config(ROOT / "backend" / "resources" / "releases.toml").rollback
    assert (r.for_backend("mock").min_llm_sentences, r.for_backend("mock").min_sentences_latency) == (20, 20)
    assert (r.for_backend("real").min_llm_sentences, r.for_backend("real").min_sentences_latency) == (100, 100)
    assert r.for_backend("real").min_frames == r.min_frames         # cỡ mẫu theo frame không đổi
    real = {n: fake_version(n, n) for n in ("stable", "canary")}
    real["stable"].composer.client = SimpleNamespace(backend_kind="real")
    m = ReleaseManager(cfg(), real, clock=Clock())
    feed(m, "stable", llm=200)
    feed(m, "canary", llm=99, first_fail=99)
    assert not _rolled(m)
    m.observe_sentence("canary", SimpleNamespace(source="llm", first_pass_ok=False, retries=1), 50)
    assert _rolled(m) and m.status()["rollback_config"]["min_llm_sentences"] == 100


def test_no_rollback_before_minimum_sample_size(tmp_path: Path) -> None:
    m = manager(tmp_path / "a")
    feed(m, "stable")
    feed(m, "canary", llm=19, first_fail=19, errors=19, frames=299, frame_ms=900, sentence_ms=900)
    assert not _rolled(m)                                    # mọi chỉ số tệ nhưng chưa đủ mẫu
    assert not any(c["sufficient"] for c in m.last_checks)
    m2 = manager(tmp_path / "b")
    feed(m2, "stable")
    feed(m2, "canary", sessions=2, first_fail=25)            # đủ câu nhưng mới 2 phiên
    assert not _rolled(m2)
    feed(m2, "canary", sessions=1, llm=0, frames=0)
    assert _rolled(m2)


def test_identical_versions_do_not_violate() -> None:
    c = cfg().rollback
    side = {"sessions": 10, "first_pass_n": 50, "llm_sentences": 50, "frames": 1000, "sentences": 50,
            "first_pass_rate": 0.9, "frame_p95_ms": 120.0, "sentence_p95_ms": 30.0, "error_rate": 0.04}
    assert not any(x["violated"] for x in compare(c, side, dict(side)))


# ---- rollback: nhật ký + trạng thái ---------------------------------------------------------------------------------
def test_rollback_is_logged_with_both_sides_and_persists(tmp_path: Path) -> None:
    clock = Clock()
    m = manager(tmp_path, clock=clock)
    started = [m.assign(secrets.token_hex(4)) for _ in range(200)]
    clock.t += 42
    feed(m, "stable")
    feed(m, "canary", first_fail=10)
    assert _rolled(m)
    lines = [json.loads(x) for x in (tmp_path / "rollbacks.jsonl").read_text("utf-8").splitlines()]
    rec = lines[-1]
    assert rec["event"] == "rollback" and rec["kind"] == "auto" and rec["ts"]
    assert rec["seconds_since_canary_start"] == 42
    assert rec["canary_sessions_total"] == sum(v.name == "canary" for v in started)
    assert set(rec["metrics"]) == {"stable", "canary"} and rec["metrics"]["canary"]["first_pass_rate"] == 0.6
    assert rec["versions"] == {"stable": "m1+prompt-v1+schema-v1", "canary": "m2+prompt-v1+schema-v1"}
    # sau rollback: phiên mới đều vào stable; khởi động lại vẫn tắt canary
    assert {m.assign(secrets.token_hex(4)).name for _ in range(300)} == {"stable"}
    again = manager(tmp_path)
    assert not again.canary_enabled and again.rollbacks[-1]["event"] == "rollback"
    # canary MỚI (đổi prompt) thì chạy lại
    new = ReleaseManager(cfg(canary={"bundle": "b", "prompt": "v2", "schema": "v1"}),
                         {"stable": fake_version("stable", "m1"), "canary": fake_version("canary", "m3")},
                         tmp_path / "state.json", tmp_path / "rollbacks.jsonl")
    assert new.canary_enabled


def test_manual_rollback_and_resume(tmp_path: Path) -> None:
    m = manager(tmp_path)
    rec = m.rollback("kiểm tra thủ công")
    assert rec["kind"] == "manual" and rec["reason"] == "kiểm tra thủ công" and "metrics" in rec
    with pytest.raises(ValueError):
        m.rollback("lần hai")
    res = m.resume("đã sửa")
    assert res["event"] == "resume" and m.canary_enabled
    assert manager(tmp_path).canary_enabled                  # trạng thái lưu: bật lại


# ---- máy chủ: API, CLI, nhãn phiên bản trong trace -----------------------------------------------------------------
class OtherPredictor(FakePredictor):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(stream=StreamParams(stride_ms=100, n_stable=1, threshold=0.5), version="fake-v2")


def two_version_app(tmp_path: Path, percent: float, exporter: InMemorySpanExporter | None = None,
                    max_sessions: int = 4) -> tuple[TestClient, ReleaseManager]:
    s = live_settings(tmp_path).model_copy(update={"live_max_sessions": max_sessions})
    tel = Telemetry(settings=s, exporters=[exporter] if exporter else [], sample_s=1e-9)
    rel = build_release(s, tel, predictor=FakePredictor(), composer=mock_composer(s, tmp_path), cfg=cfg(percent),
                        loader=lambda p: OtherPredictor(), skip_gate=True)      # test router/trace, không phải test cổng
    app = create_app(s, extractor_factory=FakeExtractor, extra_hosts=("testserver",), telemetry=tel,  # type: ignore[arg-type]
                     release=rel)
    return TestClient(app), rel


def play(client: TestClient, frames: int = 30) -> dict[str, Any]:
    with client.websocket_connect("/ws") as ws:
        hello = ws.receive_json()
        for i in range(frames):
            ws.send_bytes(HEADER.pack(float(i * 100)) + jpeg(i % 3))
            time.sleep(0.004)
        for _ in range(400):
            m = ws.receive_json()
            if m["type"] == "gloss" and m["gloss"] == "hiểu":
                ws.send_text(json.dumps({"type": "end_sentence"}))
            if m["type"] == "sentence":
                break
        time.sleep(0.1)
    return hello


def test_session_spans_carry_their_own_version(tmp_path: Path) -> None:
    exp = InMemorySpanExporter()
    client, rel = two_version_app(tmp_path, 100, exp)
    hello = play(client)
    assert hello["release"] == "canary" and hello["version"] == "fake-v2+prompt-v1+schema-v1"
    spans = list(exp.get_finished_spans())
    names = {sp.name for sp in spans}
    assert {"frame", "mediapipe", "sentence", "compose", "llm.attempt"} <= names
    for sp in spans:
        a = sp.attributes or {}
        assert a.get("release.name") == "canary" and a.get("visign.version") == "fake-v2+prompt-v1+schema-v1", sp.name
    st = client.get("/api/release").json()
    assert st["sessions_total"]["canary"] == 1 and st["metrics"]["canary"]["frames"] > 0
    assert st["metrics"]["canary"]["sentences"] == 1
    # rollback thủ công qua API -> phiên mới vào stable
    r = client.post("/api/release/rollback", json={"reason": "thử nút dashboard"})
    assert r.status_code == 200 and r.json()["record"]["kind"] == "manual"
    exp.clear()
    hello2 = play(client)
    assert hello2["release"] == "stable"
    assert all((sp.attributes or {}).get("release.name") == "stable" for sp in exp.get_finished_spans())
    assert client.post("/api/release/rollback", json={"reason": "x"}).status_code == 409
    log = [json.loads(x) for x in (tmp_path / "logs" / "rollbacks.jsonl").read_text("utf-8").splitlines()]
    assert log[-1]["reason"] == "thử nút dashboard" and log[-1]["metrics"]["canary"]["sentences"] == 1


def test_release_post_requires_json_and_local_origin(tmp_path: Path) -> None:
    client, rel = two_version_app(tmp_path, 10)
    assert client.post("/api/release/rollback", content="reason=x",
                       headers={"content-type": "application/x-www-form-urlencoded"}).status_code == 415
    assert client.post("/api/release/rollback", json={"reason": "x"},
                       headers={"origin": "https://evil.example"}).status_code == 403
    assert rel.canary_enabled
    assert client.post("/api/release/rollback", json={"reason": "x"},
                       headers={"origin": "http://127.0.0.1:5173"}).status_code == 200
    assert not rel.canary_enabled


def test_max_sessions_limit(tmp_path: Path) -> None:
    client, _ = two_version_app(tmp_path, 10, max_sessions=1)
    with client.websocket_connect("/ws") as ws1:
        assert ws1.receive_json()["type"] == "hello"
        with client.websocket_connect("/ws") as ws2:
            assert ws2.receive_json()["type"] == "warning"
    client2, _ = two_version_app(tmp_path / "b", 10, max_sessions=2)
    with client2.websocket_connect("/ws") as a, client2.websocket_connect("/ws") as b:
        assert a.receive_json()["type"] == "hello" and b.receive_json()["type"] == "hello"


def test_cli_rollback_without_server_writes_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import backend.release.__main__ as cli

    toml = tmp_path / "releases.toml"
    toml.write_text('[versions.stable]\nbundle = "a"\nprompt = "v1"\nschema = "v1"\n'
                    '[versions.canary]\nbundle = "b"\nprompt = "v1"\nschema = "v1"\n', encoding="utf-8")
    s = Settings(_env_file=None, release_config_path=toml, release_state_path=tmp_path / "state.json",  # type: ignore[call-arg]
                 rollback_log_path=tmp_path / "rollbacks.jsonl")
    monkeypatch.setattr(cli, "get_settings", lambda: s)
    monkeypatch.setattr(cli, "call", lambda *a, **k: None)          # máy chủ không chạy
    assert cli.main(["rollback", "--reason", "máy chủ tắt"]) == 0
    rec = json.loads((tmp_path / "rollbacks.jsonl").read_text("utf-8").splitlines()[-1])
    assert rec["kind"] == "manual-offline" and rec["reason"] == "máy chủ tắt"
    c = load_release_config(toml)
    m = ReleaseManager(c, {"stable": fake_version("stable", "m1"), "canary": fake_version("canary", "m2")},
                       tmp_path / "state.json", tmp_path / "rollbacks.jsonl")
    assert not m.canary_enabled
    assert cli.main(["resume", "--reason", "đã sửa"]) == 0
    assert ReleaseManager(c, {"stable": fake_version("stable", "m1"), "canary": fake_version("canary", "m2")},
                          tmp_path / "state.json", None).canary_enabled
