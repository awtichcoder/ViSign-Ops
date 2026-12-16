"""GĐ6: kịch bản canary và rollback, chạy với LLM mock, mỗi kịch bản nhiều vòng.

    python -m tools.canary_drills --rounds 3                # mọi kịch bản -> docs/gd6/drills.md + .json
    python -m tools.canary_drills --only aa --rounds 1      # một kịch bản, không ghi docs
    python -m tools.canary_drills --gate                    # mỗi kịch bản qua cổng phát hành -> docs/gd6/gate.md

Thí nghiệm C của GĐ7 (experiments/exp_c_canary.py) gọi lại `run_one` và `run_gate_drill` với seed mới.
Kịch bản rollback CỐ Ý bỏ cổng phát hành (`skip_gate=True`): canary lỗi phải vào được thì mới thử được rollback.

Mỗi vòng: máy chủ live THẬT (uvicorn, 127.0.0.1, cổng ngẫu nhiên, nhiều phiên), stable + canary dựng bằng
`backend.release.build_release` với ngưỡng rollback lấy từ backend/resources/releases.toml (giống lúc chạy thật), tỷ
lệ canary 10%. Lưu lượng: `tools.replay_traffic`, 8 phiên song song phát video QIPEDC qua camera giả (keypoint tra sẵn,
xem docstring của replay_traffic). Đo: có rollback không, thời gian từ lúc bật canary tới rollback, số phiên canary
(bị ảnh hưởng), và sau rollback còn phiên MỚI nào vào canary không.

Kịch bản:
- aa             A/A: canary giống hệt stable -> mọi rollback là rollback nhầm.
- weak_model     (a) gói LSTM train 1 epoch (models/drills/, không lẫn vào models/recognizer).
- prompt_noex    (b) prompt bỏ ví dụ. LLM mock KHÔNG đọc prompt, nên mô phỏng hậu quả: prompt không có ví dụ thì
                 lần thử đầu sai định dạng với xác suất P_NO_EXAMPLE (giả định, ghi trong báo cáo).
- schema_broken  (c) schema sai: schema mới bắt thêm trường `language` mà prompt không yêu cầu -> mọi lần thử sai.
- latency        (d) độ trễ tăng giả lập: mô hình nhận dạng của canary chậm thêm DELAY_MS mỗi lần suy luận.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import socket
import statistics
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from backend.compose.prompt import SYSTEM_PROMPT_TEMPLATE, PromptSpec, register_prompt
from backend.config import ROOT, Settings, get_settings
from backend.llm.client import LLMClient, LLMResult, Message
from backend.llm.mock import MockBackend
from backend.recognition.bundle import BundleConfig, configure_inference_threads, load_bundle, save_bundle
from backend.release import ReleaseManager, build_release, bundle_path, load_release_config
from backend.release.config import ReleaseConfig
from backend.release.gate import GateRecord, GateStore
from backend.schemas.translation import SignTranslation, register_schema
from tools.replay_traffic import CachedExtractor, KeypointCache, frame_config, load_clips, run_traffic, summarize

OUT_DIR = ROOT / "docs" / "gd6"
RAW_DIR = ROOT / "logs" / "canary_raw"          # độ trễ từng frame/câu theo phiên, cho tools.canary_aa_permute
GATE_DIR = ROOT / "logs" / "release_gate_drills"        # kết quả cổng của các canary lỗi, tách khỏi logs/release_gate
GATE_SECONDS = 25.0                                     # cổng: chạy máy chủ ngắn, router 100% vào canary
PROGRESS = ROOT / "logs" / "canary_drills_progress.jsonl"   # mỗi vòng xong ghi 1 dòng, để --resume chạy tiếp
DRILL_MODELS = ROOT / "models" / "drills"
PARALLEL = 8
CLIPS_PER_SESSION = 8
CANARY_PERCENT = 10.0
AA_SECONDS = 360.0               # A/A chạy đủ giờ (đo rollback nhầm)
MAX_SECONDS = 480.0              # kịch bản lỗi: dừng khi rollback (+ AFTER_ROLLBACK_S) hoặc hết giờ
AFTER_ROLLBACK_S = 20.0          # chạy thêm để kiểm tra phiên mới đều vào stable
P_NO_EXAMPLE = 0.4               # giả định cho (b)
DELAY_MS = 80.0                  # (d)
WEAK_EPOCHS = 1                  # (a)
NOEX_PROMPT = "v1-noex"
BROKEN_SCHEMA = "v2-drill-language"


# ---- phiên bản lỗi có chủ đích (chỉ đăng ký trong công cụ này) ----------------------------------------------------
class SignTranslationWithLanguage(SignTranslation):
    """Schema "mới" bắt thêm trường language, nhưng prompt v1 không yêu cầu -> LLM không trả, mọi lần thử sai."""

    language: Literal["vi"]


def register_drill_versions() -> None:
    register_prompt(PromptSpec(NOEX_PROMPT, SYSTEM_PROMPT_TEMPLATE.split("\nVí dụ:")[0]))
    register_schema(BROKEN_SCHEMA, SignTranslationWithLanguage)


class PromptAwareMock(MockBackend):
    """LLM mock dùng chung cho stable và canary. Prompt KHÔNG có ví dụ -> lần thử đầu sai định dạng với xác suất p
    (giả định của kịch bản b). Prompt có ví dụ -> luôn đúng (như MockBackend)."""

    def __init__(self, p_no_example: float = P_NO_EXAMPLE, seed: int = 0) -> None:
        super().__init__()
        self.p = p_no_example
        self.rng = random.Random(seed)
        self._lock = threading.Lock()
        self._bad = {f: MockBackend(faults=[f]) for f in ("bad_json", "missing_field", "wrong_gloss")}

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, json_mode: bool) -> LLMResult:
        first_attempt = sum(m["role"] == "assistant" for m in messages) == 0
        no_example = "Ví dụ:" not in messages[0]["content"]
        with self._lock:
            fault = self.rng.choice(sorted(self._bad)) if (no_example and first_attempt and self.rng.random() < self.p) \
                else None
            self.calls += 1
        backend = self._bad[fault] if fault else MockBackend()
        return backend.complete(messages, max_tokens=max_tokens, temperature=temperature, json_mode=json_mode)


class DelayedPredictor:
    """Mô hình canary chậm thêm `delay_s` mỗi lần suy luận (kịch bản d). Đổi tên phiên bản để phân biệt."""

    def __init__(self, inner: Any, delay_s: float) -> None:
        self.inner, self.delay_s = inner, delay_s
        self.config = inner.config.model_copy(update={"version": f"{inner.config.version}-delay{delay_s * 1000:.0f}ms"})
        self.labels, self.blank_index = inner.labels, inner.blank_index

    def predict_proba(self, feats: Any) -> Any:
        time.sleep(self.delay_s)
        return self.inner.predict_proba(feats)


def train_weak_bundle(stable_dir: Path, epochs: int = WEAK_EPOCHS, seed: int = 7) -> Path:
    """Gói LSTM train ít epoch (dùng lại hàm huấn luyện, KHÔNG ghi báo cáo docs/gd2). Có sẵn thì dùng lại."""
    import numpy as np

    from backend.recognition.bundle import BLANK
    from backend.vocab import load_vocab
    from training.data import AugmentConfig, build_set
    from training.data import load_clips as load_train_clips
    from training.train import ARCH_KWARGS, choose_split, train_one

    for p in sorted(DRILL_MODELS.glob(f"*-drill-{epochs}ep/bundle.json")):
        return p.parent
    # đọc cấu hình stable TRƯỚC khi train: thiếu gói thì dừng ngay, không mất thời gian train
    stable = BundleConfig.model_validate_json((stable_dir / "bundle.json").read_text("utf-8"))
    vocab = load_vocab()
    labels = vocab.labels + [BLANK]
    blank = len(labels) - 1
    mode, train, val, _ = choose_split(load_train_clips(), None)
    val_set = build_set(val, 40, blank, np.random.default_rng(seed + 1000),
                        aug=AugmentConfig() if mode == "bootstrap" else None)
    print(f"  train gói yếu: {epochs} epoch, {len(train)} clip")
    model, history = train_one("lstm", train, val_set, len(labels), blank, epochs, 48, seed)
    cfg = BundleConfig(version=f"lstm-voc{vocab.version}-{mode}-drill-{epochs}ep", arch="lstm",
                       arch_kwargs=ARCH_KWARGS["lstm"], labels=labels, vocab_version=vocab.version,
                       stream=stable.stream,               # cùng tham số cửa sổ trượt với stable
                       training={"mode": mode, "epochs": epochs, "seed": seed, "history": history,
                                 "note": "GĐ6 kịch bản canary (a): cố ý train ít epoch"})
    return save_bundle(model, cfg, DRILL_MODELS)


@dataclass
class Scenario:
    key: str
    title: str
    expect_rollback: bool
    duration_s: float


SCENARIOS = [
    Scenario("aa", "A/A: canary giống hệt stable", False, AA_SECONDS),
    Scenario("weak_model", f"(a) gói mô hình train {WEAK_EPOCHS} epoch", True, MAX_SECONDS),
    Scenario("prompt_noex", f"(b) prompt bỏ ví dụ (giả định: {P_NO_EXAMPLE:.0%} lần thử đầu sai)", True, MAX_SECONDS),
    Scenario("schema_broken", "(c) schema sai (bắt thêm trường prompt không yêu cầu)", True, MAX_SECONDS),
    Scenario("latency", f"(d) mô hình canary chậm thêm {DELAY_MS:.0f} ms/lần suy luận", True, MAX_SECONDS),
]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def mock_client(settings: Settings, seed: int) -> LLMClient:
    return LLMClient(PromptAwareMock(seed=seed), settings)


@dataclass(frozen=True)
class DrillOptions:
    """Mặc định = GĐ6 (mock). Thí nghiệm C đổi seed, và với LLM thật đổi thêm client, % canary."""

    seed_base: int = 0                  # seed của vòng r = seed_base + r
    canary_percent: float = CANARY_PERCENT
    parallel: int = PARALLEL
    after_rollback_s: float = AFTER_ROLLBACK_S
    mock_llm: bool = True
    client_factory: Callable[[Settings, int], Any] = mock_client
    abort: Callable[[], bool] | None = None         # dừng sớm (hết hạn mức gọi LLM)
    raw_dir: Path = RAW_DIR
    otel_project: str = "visign-canary-drills"


GD6 = DrillOptions()


def release_config(base: ReleaseConfig, key: str, weak_dir: Path, percent: float = CANARY_PERCENT) -> ReleaseConfig:
    stable = base.versions["stable"].model_dump(by_alias=True)
    canary = {**stable, "enabled": True, "note": key}
    if key == "weak_model":
        canary["bundle"] = str(weak_dir)
    elif key == "prompt_noex":
        canary["prompt"] = NOEX_PROMPT
    elif key == "schema_broken":
        canary["schema"] = BROKEN_SCHEMA
    return ReleaseConfig.model_validate({"router": {"canary_percent": percent},
                                         "versions": {"stable": stable, "canary": canary},
                                         "rollback": base.rollback.model_dump(), "gate": base.gate.model_dump()})


def dump_raw(rel: ReleaseManager, name: str, t0: float, raw_dir: Path = RAW_DIR) -> None:
    """Số liệu theo phiên của một vòng (chỉ thời điểm và độ trễ, không có nội dung)."""
    raw: dict[str, Any] = {}
    for side, st in rel.stats.items():
        raw[side] = {"sessions": {sid: t - t0 for sid, t in st.sessions.items()},
                     "frames": [(round(t - t0, 3), round(ms, 2), sid) for t, ms, sid in list(st.frames)],
                     "glosses": [(round(t - t0, 3), sid) for t, _, sid in list(st.glosses)],
                     "sentences": [(round(s.t - t0, 3), round(s.e2e_ms, 2), s.sid) for s in list(st.sentences)]}
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{name}.json").write_text(json.dumps(raw), encoding="utf-8")


def run_one(sc: Scenario, rnd: int, settings: Settings, clips: list[Any], cache: KeypointCache, weak_dir: Path,
            phoenix: bool, record: bool = False, opts: DrillOptions = GD6, skip_gate: bool = True) -> dict[str, Any]:
    """record: chỉ ghi lưu lượng (tắt rollback tự động) cho tools.canary_aa_permute.
    skip_gate=False: canary phải có kết quả ĐẠT trong settings.release_gate_dir (xem run_gate_drill)."""
    import uvicorn

    from backend.live.server import create_app
    from backend.observability.tracing import Telemetry

    base = load_release_config(settings.release_config_path)
    seed = opts.seed_base + rnd
    if record:
        base.rollback.auto = False
    with tempfile.TemporaryDirectory(prefix="visign_canary_") as tmp_s:
        tmp = Path(tmp_s)
        port = _free_port()
        s = settings.model_copy(update={
            "mock_llm": opts.mock_llm, "live_port": port, "live_max_sessions": opts.parallel + 2, "compose_cache_size": 0,
            "live_trace_path": tmp / "trace.jsonl", "live_keypoint_log_path": tmp / "kp.jsonl",
            "compose_log_path": tmp / "compose.jsonl", "alert_log_path": tmp / "alerts.jsonl",
            "monitor_state_path": tmp / "daily.json", "release_state_path": tmp / "state.json",
            "rollback_log_path": tmp / "rollbacks.jsonl", "otel_project": opts.otel_project,
            "trace_frame_sample_s": 1.0, "tracing_enabled": phoenix})
        tel = Telemetry.from_settings(s)
        rel: ReleaseManager = build_release(s, tel, cfg=release_config(base, sc.key, weak_dir, opts.canary_percent),
                                            client=opts.client_factory(s, seed), skip_gate=skip_gate)
        if sc.key == "latency" and "canary" in rel.versions:
            rel.versions["canary"].predictor = DelayedPredictor(rel.versions["canary"].predictor, DELAY_MS / 1000)
        rolled: dict[str, Any] = {}
        done = threading.Event()

        def on_rec(rec: dict[str, Any]) -> None:
            if rec.get("event") == "rollback" and "t" not in rolled:
                rolled.update(t=time.monotonic(), rec=rec)
                done.set()

        rel.listeners.append(on_rec)
        app = create_app(s, extractor_factory=lambda: CachedExtractor(cache), telemetry=tel, release=rel)
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                               ws_max_size=s.live_max_frame_kb * 1024 + 64))
        srv = threading.Thread(target=server.run, daemon=True)
        srv.start()
        while not server.started:
            time.sleep(0.05)
        t0 = time.monotonic()
        if rel.canary_enabled:
            rel.canary_started = t0                         # bật canary đúng lúc lưu lượng bắt đầu
        aborted = False
        sessions: list[dict[str, Any]] = []

        def on_session(r: dict[str, Any]) -> None:
            r["t_end"] = time.monotonic() - t0
            sessions.append(r)

        async def traffic() -> list[dict[str, Any]]:
            stop = asyncio.Event()

            async def watch() -> None:
                nonlocal aborted
                while not stop.is_set():
                    if "t" in rolled and time.monotonic() - rolled["t"] >= opts.after_rollback_s:
                        stop.set()
                    if opts.abort is not None and opts.abort():
                        aborted = True
                        stop.set()
                    await asyncio.sleep(0.2)

            w = asyncio.create_task(watch())
            res = await run_traffic(f"ws://127.0.0.1:{port}/ws", clips, opts.parallel, sc.duration_s, CLIPS_PER_SESSION,
                                    seed=seed, stop=stop, on_session=on_session)
            stop.set()
            await w
            return res

        results = asyncio.run(traffic())
        status = rel.status()
        dump_raw(rel, f"{sc.key}{'_record' if record else ''}_{rnd}", t0, opts.raw_dir)
        server.should_exit = True
        srv.join(30)
        if srv.is_alive():
            raise RuntimeError("máy chủ kịch bản không tắt")
        tel.shutdown()

    counts = {side: {"all": len(xs), "llm": sum(x.needs_llm for x in xs)} for side, st in rel.stats.items()
              for xs in [[x for x in list(st.sentences) if not rolled or x.t <= rolled["t"]]]}
    rb = rolled.get("rec")
    t_rb = (rolled["t"] - t0) if rolled else None
    # phiên mở SAU rollback mà vẫn vào canary (phải bằng 0)
    after = [r for r in results if rolled and r.get("t_hello") is not None and r["t_hello"] > rolled["t"]]
    return {
        "scenario": sc.key, "round": rnd, "seed": seed, "aborted": aborted, "llm_backend": rel.llm_backend,
        "canary_configured": status["canary_configured"],
        "gate_reason": None if rel.gate is None else rel.gate.reason, "versions": rel.version_ids(),
        "rolled_back": rb is not None, "seconds_to_rollback": None if t_rb is None else round(t_rb, 1),
        "sentences_seen": counts,           # từ lúc bật canary tới rollback (hoặc tới hết giờ), kể cả ngoài cửa sổ 15 phút
        "canary_percent": opts.canary_percent, "parallel": opts.parallel,
        "reason": rb["reason"] if rb else None,
        "violated": [c["rule"] for c in rb["checks"] if c["violated"]] if rb else [],
        "canary_sessions_affected": rb["canary_sessions_total"] if rb else status["sessions_total"]["canary"],
        "sessions_total": sum(status["sessions_total"].values()),
        "new_canary_sessions_after_rollback": sum(1 for r in after if r.get("release") == "canary"),
        "sessions_after_rollback": len(after),
        "metrics_at_rollback": rb["metrics"] if rb else None, "metrics_end": status["metrics"],
        "replay": summarize(results), "duration_s": round(time.monotonic() - t0, 1),
    }


def run_gate_drill(sc: Scenario, settings: Settings, clips: list[Any], cache: KeypointCache, weak_dir: Path,
                   phoenix: bool, opts: DrillOptions = GD6, gate_dir: Path = GATE_DIR,
                   known: dict[str, GateRecord] | None = None) -> dict[str, Any]:
    """Cho canary của kịch bản đi ĐÚNG đường phát hành: chấm cổng, rồi dựng máy chủ có cổng và phát lưu lượng ngắn.

    Router đặt 100% vào canary, nên nếu cổng không chặn thì mọi phiên đều là canary. known: kết quả đã chấm theo vân
    tay phiên bản (A/A và kịch bản độ trễ cùng gói + prompt + schema nên dùng chung một kết quả)."""
    from tools.release_gate import run_gate

    s = settings.model_copy(update={"release_gate_dir": gate_dir, "mock_llm": opts.mock_llm, "compose_cache_size": 0})
    cfg = release_config(load_release_config(settings.release_config_path), sc.key, weak_dir, 100.0)
    spec = cfg.versions["canary"]
    known = {} if known is None else known
    if spec.fingerprint() not in known:
        known[spec.fingerprint()] = run_gate(s, cfg, client=opts.client_factory(s, opts.seed_base), verbose=False,
                                             store=GateStore(gate_dir))
    rec = known[spec.fingerprint()]
    short = Scenario(sc.key, sc.title, False, GATE_SECONDS)
    r = run_one(short, 0, s, clips, cache, weak_dir, phoenix, skip_gate=False,
                opts=replace(opts, canary_percent=100.0))
    return {"scenario": sc.key, "title": sc.title, "passed": rec.passed, "reason": rec.reason or None,
            "checks": [c.model_dump() for c in rec.checks], "details": rec.details, "versions": rec.versions,
            "server": {"canary_configured": r["canary_configured"], "gate_reason": r["gate_reason"],
                       "canary_sessions": r["canary_sessions_affected"], "sessions": r["sessions_total"]}}


def gate_report(rows: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    def cell(r: dict[str, Any], rule: str) -> str:
        cs = [c for c in r["checks"] if c["rule"] == rule]
        return "<br>".join(f"{100 * c['canary']:.1f} / {100 * c['stable']:.1f} (cận {100 * c['bound']:+.1f})"
                           f"{'' if c['passed'] else ' ✗'}" for c in cs) or "–"

    g = meta["gate"]
    md = ["# Cổng phát hành: kết quả trên các kịch bản", "",
          f"Sinh tự động ({meta['date']}), LLM **{meta['llm_backend']}**. Mỗi canary được chấm bằng "
          "`tools.release_gate`, rồi máy chủ live được dựng với cổng BẬT và router đặt **100%** phiên vào canary trong "
          f"{GATE_SECONDS:g} s: nếu cổng không chặn thì mọi phiên đều là canary.", "",
          f"Kiểm định không thua kém, cận tin cậy {g['confidence']:.0%} một phía của (canary − stable). Chặn khi: cận dưới của accuracy hoặc "
          f"macro-F1 < −{g['max_drop_pp']:g} điểm; cận trên của số gloss phát nhầm trên 100 từ > +{g['false_emission_margin_pp']:g}; prompt/schema "
          f"mới thì cận dưới của pass schema lần đầu ({g['first_pass_n']} chuỗi) < −{g['first_pass_margin_pp']:g} điểm. "
          "Ô = canary / stable (cận của hiệu), đơn vị %.", "",
          "| canary | accuracy | macro-F1 | phát nhầm / 100 từ | pass schema lần đầu | cổng | phiên vào canary / tổng (router 100%) |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['title']} | {cell(r, 'accuracy')} | {cell(r, 'macro_f1')} | {cell(r, 'false_emission')} | "
                  f"{cell(r, 'first_pass')} | {'đạt' if r['passed'] else '**CHẶN**'} | "
                  f"{r['server']['canary_sessions']} / {r['server']['sessions']} |")
    n = rows[0]["details"]["clips"]
    md += ["", "Số mẫu test theo nguồn: " + ", ".join(f"{k} {v}" for k, v in n.items())
           + ". Nguồn 0 mẫu thì bỏ qua.", ""]
    return "\n".join(md)


def report(runs: list[dict[str, Any]], meta: dict[str, Any]) -> str:
    rcfg = meta["rollback"]
    md = ["# GĐ6: kịch bản canary và rollback (thí nghiệm C)", "",
          f"Sinh tự động bởi `python -m tools.canary_drills --rounds {meta['rounds']}` ({meta['date']}). LLM **mock**. "
          f"Máy chủ live thật (127.0.0.1), {PARALLEL} phiên song song phát video QIPEDC ({meta['clips']} video, "
          f"{CLIPS_PER_SESSION} video/phiên, {meta['fps']:g} FPS, JPEG q{meta['jpeg']}), canary {CANARY_PERCENT:g}% "
          "chia theo phiên. Ngưỡng rollback lấy từ `backend/resources/releases.toml`:", "",
          f"- pass schema lần đầu thấp hơn > {rcfg['first_pass_drop_pp']:g} điểm %; p95 độ trễ (frame hoặc ghép câu) "
          f"cao hơn > {rcfg['latency_p95_ratio'] - 1:.0%} và > {rcfg['latency_min_abs_ms']:g} ms, và phần vượt lớn hơn sai số đo "
          f"(bootstrap theo phiên, tin cậy {rcfg['latency_confidence']:.0%}); tỷ lệ lỗi cao hơn > "
          f"{rcfg['error_rate_ratio']:g} lần (sàn {rcfg['error_rate_floor']:.0%}); số gloss mỗi frame thấp hơn "
          f"{rcfg['gloss_rate_ratio']:g} lần;",
          f"- cỡ mẫu tối thiểu mỗi bên: {rcfg['min_sessions']} phiên, {rcfg['min_llm_sentences']} câu có gọi LLM, "
          f"{rcfg['min_frames']} frame (độ trễ), {rcfg['min_frames_gloss']} frame (gloss mỗi frame), "
          f"{rcfg['min_sentences_latency']} câu (độ trễ ghép câu).", "",
          "Thời gian = từ lúc bật canary (lưu lượng bắt đầu) tới lúc rollback. Phiên bị ảnh hưởng = số phiên đã vào "
          "canary tới lúc rollback (phiên đang chạy giữ phiên bản tới khi đóng). A/A chạy đủ "
          f"{AA_SECONDS:g} s; kịch bản lỗi tối đa {MAX_SECONDS:g} s.", "",
          "| kịch bản | vòng | rollback | thời gian (s) | phiên canary bị ảnh hưởng / tổng phiên | ngưỡng vi phạm | "
          "phiên mới vào canary sau rollback |",
          "|---|---|---|---|---|---|---|"]
    for r in runs:
        md.append(f"| {r['title']} | {r['round']} | {'**có**' if r['rolled_back'] else 'không'} | "
                  f"{'' if r['seconds_to_rollback'] is None else r['seconds_to_rollback']} | "
                  f"{r['canary_sessions_affected']} / {r['sessions_total']} | {', '.join(r['violated']) or '–'} | "
                  f"{r['new_canary_sessions_after_rollback'] if r['rolled_back'] else '–'} |")
    md += ["", "## Tóm tắt", "", "| kịch bản | mong đợi | rollback | thời gian trung vị (min–max, s) | "
           "phiên canary bị ảnh hưởng (trung vị) |", "|---|---|---|---|---|"]
    for sc in SCENARIOS:
        rs = [r for r in runs if r["scenario"] == sc.key]
        if not rs:
            continue
        ts = [r["seconds_to_rollback"] for r in rs if r["seconds_to_rollback"] is not None]
        md.append(f"| {sc.title} | {'rollback' if sc.expect_rollback else 'không rollback'} | "
                  f"{sum(r['rolled_back'] for r in rs)}/{len(rs)} | "
                  + (f"{statistics.median(ts):.0f} ({min(ts):.0f}–{max(ts):.0f})" if ts else "–") + " | "
                  f"{statistics.median([r['canary_sessions_affected'] for r in rs]):.0f} |")
    aa = [r for r in runs if r["scenario"] == "aa"]
    if aa:
        md += ["", f"**Rollback nhầm (A/A): {sum(r['rolled_back'] for r in aa)}/{len(aa)} vòng** "
               f"(mỗi vòng {AA_SECONDS:g} s, ~{statistics.median(r['sessions_total'] for r in aa):.0f} phiên)."]
    md += ["", "## Chỉ số hai bên lúc rollback (hoặc lúc kết thúc nếu không rollback), vòng 1", "",
           "| kịch bản | bên | phiên | câu gọi LLM | pass lần đầu | tỷ lệ lỗi | p95 frame (ms) | p95 ghép câu (ms) | "
           "gloss/phiên | độ tin cậy gloss TB | gloss đúng (replay, recall) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        if r["round"] != 1:
            continue
        m = r["metrics_at_rollback"] or r["metrics_end"]
        for side in ("stable", "canary"):
            x = m[side]
            rp = r["replay"][side]
            md.append(f"| {r['title']} | {side} | {x['sessions']} | {x['llm_sentences']} | {_pct(x['first_pass_rate'])} | "
                      f"{_pct(x['error_rate'])} | {_num(x['frame_p95_ms'])} | {_num(x['sentence_p95_ms'])} | "
                      f"{_num(x['glosses_per_session'], 1)} | {_num(x['gloss_confidence_mean'], 2)} | {_pct(rp['gloss_recall'])} |")
    md += ["", "Cột \"gloss đúng\" chỉ có ở công cụ phát lại (biết nhãn video), máy chủ không có số này.", ""]
    return "\n".join(md)


def _pct(v: float | None) -> str:
    return "–" if v is None else f"{v:.0%}"


def _num(v: float | None, d: int = 0) -> str:
    return "–" if v is None else f"{v:.{d}f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--only", action="append", choices=[s.key for s in SCENARIOS])
    ap.add_argument("--seconds", type=float, default=None, help="giới hạn thời gian mỗi vòng (chạy thử nhanh)")
    ap.add_argument("--record-aa", type=float, default=None, metavar="GIÂY",
                    help="chỉ ghi lưu lượng A/A dài (tắt rollback tự động) -> logs/canary_raw/aa_record_*.json")
    ap.add_argument("--gate", action="store_true", help="chạy cổng phát hành cho từng kịch bản -> docs/gd6/gate.md")
    ap.add_argument("--first-round", type=int, default=1, help="số thứ tự vòng đầu (= seed)")
    ap.add_argument("--resume", action="store_true", help="dùng lại các vòng đã xong của lần chạy bị ngắt")
    args = ap.parse_args(argv)
    if args.seconds:
        for sc in SCENARIOS:
            sc.duration_s = args.seconds
    for st in (sys.stdout, sys.stderr):
        if hasattr(st, "reconfigure"):
            st.reconfigure(encoding="utf-8")
    configure_inference_threads()
    register_drill_versions()
    settings = get_settings()
    cfg = frame_config(settings)
    clips = load_clips(cfg)
    cache = KeypointCache.load_or_build(clips, cfg)
    base = load_release_config(settings.release_config_path)
    stable_dir = bundle_path(settings, "stable", base.versions["stable"])      # LIVE_BUNDLE như máy chủ live
    weak_dir = train_weak_bundle(stable_dir)
    load_bundle(weak_dir)
    from tools.phoenix_local import port_open

    phoenix = port_open(6006)
    print(f"{len(clips)} video, Phoenix {'bật' if phoenix else 'tắt'}, gói yếu {weak_dir.name}")
    if args.record_aa:
        sc = Scenario("aa", "ghi A/A", False, args.record_aa)
        for rnd in range(args.first_round, args.first_round + args.rounds):
            r = run_one(sc, 100 + rnd, settings, clips, cache, weak_dir, phoenix, record=True)
            print(f"[vòng {rnd}] ghi A/A: {r['sessions_total']} phiên, {r['metrics_end']}", flush=True)
        return 0
    if args.gate:
        known: dict[str, GateRecord] = {}
        rows = []
        for sc in SCENARIOS:
            if args.only and sc.key not in args.only:
                continue
            g = run_gate_drill(sc, settings, clips, cache, weak_dir, phoenix, known=known)
            rows.append(g)
            print(f"{sc.key}: {'đạt' if g['passed'] else 'CHẶN'} {g['reason'] or ''} {g['server']}", flush=True)
        gmeta = {"date": time.strftime("%Y-%m-%d"), "llm_backend": "mock", "gate": base.gate.model_dump()}
        md = gate_report(rows, gmeta)
        if not args.only:
            (OUT_DIR / "gate.md").write_text(md, encoding="utf-8")
            (OUT_DIR / "gate.json").write_text(json.dumps({"meta": gmeta, "rows": rows}, ensure_ascii=False, indent=1),
                                               encoding="utf-8")
        print(md)
        return 0
    runs = []
    full = not args.only and not args.seconds and args.first_round == 1    # chỉ lần chạy đủ mới ghi docs và lưu tiến độ
    finished: dict[tuple[str, int], dict[str, Any]] = {}
    if full and args.resume and PROGRESS.is_file():
        for line in PROGRESS.read_text("utf-8").splitlines():
            r = json.loads(line)
            finished[(r["scenario"], r["round"])] = r
        print(f"chạy tiếp: đã có {len(finished)} vòng")
    elif full:
        PROGRESS.parent.mkdir(parents=True, exist_ok=True)
        PROGRESS.write_text("", encoding="utf-8")
    for sc in SCENARIOS:
        if args.only and sc.key not in args.only:
            continue
        for rnd in range(args.first_round, args.first_round + args.rounds):
            if (sc.key, rnd) in finished:
                runs.append(finished[(sc.key, rnd)])
                continue
            r = run_one(sc, rnd, settings, clips, cache, weak_dir, phoenix)
            r["title"] = sc.title
            runs.append(r)
            if full:
                with PROGRESS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
            print(f"[vòng {rnd}] {sc.key}: rollback={r['rolled_back']} sau {r['seconds_to_rollback']} s, "
                  f"canary {r['canary_sessions_affected']}/{r['sessions_total']} phiên, {r['violated']}, "
                  f"phiên canary mới sau rollback {r['new_canary_sessions_after_rollback']}, "
                  f"replay {r['replay']}", flush=True)
    meta = {"rounds": args.rounds, "date": time.strftime("%Y-%m-%d"), "clips": len(clips), "fps": cfg.max_fps,
            "jpeg": cfg.jpeg_quality, "rollback": base.rollback.model_dump(), "p_no_example": P_NO_EXAMPLE,
            "delay_ms": DELAY_MS, "weak_bundle": weak_dir.name, "parallel": PARALLEL,
            "canary_percent": CANARY_PERCENT}
    md = report(runs, meta)
    if full:
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "drills.md").write_text(md, encoding="utf-8")
        (OUT_DIR / "drills.json").write_text(json.dumps({"meta": meta, "runs": runs}, ensure_ascii=False, indent=1,
                                                        default=str), encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
