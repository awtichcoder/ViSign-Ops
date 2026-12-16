"""Số liệu giám sát của tiến trình live (dùng chung mọi phiên): độ trễ, FPS, frame bỏ, ghép câu, token, chi phí.

Monitor nhận sự kiện từ pipeline (frame nhận/bỏ/xong, gloss, câu, số liệu trình duyệt), giữ chuỗi theo thời gian
trong bộ nhớ (HISTORY 10 phút), tính p50/p95 và tỷ lệ theo cửa sổ cho dashboard (/api/monitor), và gọi AlertEngine.
Token/chi phí theo ngày được ghi ra MONITOR_STATE_PATH để quy tắc "token trong ngày" đúng qua các lần khởi động lại.
Không giữ nội dung frame hay keypoint; chỉ giữ tên gloss (để phát hiện gloss lặp) trong bộ nhớ.
"""

from __future__ import annotations

import json
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.observability.alerts import AlertEngine, stat
from backend.observability.config import (
    ConsecutiveErrorRule,
    DailyTokensRule,
    GlossRepeatRule,
    LatencyRule,
    MonitoringConfig,
    RatioRule,
    StreakRule,
    WindowMeanRule,
)
from backend.observability.tracing import FrameTimeline

if TYPE_CHECKING:
    from backend.compose.composer import ComposeResult

LATENCY_KEYS = ("frame_e2e_ms", "client_e2e_ms", "sentence_e2e_ms", "compose_ms", "llm_attempt_ms")
RETENTION_S = 900.0


@dataclass
class DailyUsage:
    """Token và chi phí theo ngày (giờ máy), ghi ra file JSON nhỏ sau mỗi câu có gọi LLM."""

    path: Path | None = None
    today: Callable[[], str] = lambda: date.today().isoformat()

    def __post_init__(self) -> None:
        self.data: dict[str, dict[str, float]] = {}
        if self.path is not None and self.path.exists():
            try:
                self.data = json.loads(self.path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                self.data = {}

    def add(self, tokens_in: int, tokens_out: int, cost: float) -> None:
        d = self.data.setdefault(self.today(), {"input": 0, "output": 0, "cost_usd": 0.0, "calls": 0})
        d["input"] += tokens_in
        d["output"] += tokens_out
        d["cost_usd"] = round(d["cost_usd"] + cost, 8)
        d["calls"] += 1
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            keep = dict(sorted(self.data.items())[-30:])           # giữ 30 ngày gần nhất
            self.path.write_text(json.dumps(keep, indent=1), encoding="utf-8")

    def today_summary(self) -> dict[str, float]:
        return dict(self.data.get(self.today(), {"input": 0, "output": 0, "cost_usd": 0.0, "calls": 0}))

    def today_tokens(self) -> int:
        d = self.today_summary()
        return int(d["input"] + d["output"])


@dataclass
class Monitor:
    config: MonitoringConfig
    alert_log: Path | None = None
    state_path: Path | None = None
    clock: Callable[[], float] = time.monotonic
    wall: Callable[[], datetime] = lambda: datetime.now(UTC)
    today: Callable[[], str] = lambda: date.today().isoformat()
    price: Mapping[str, Any] = field(default_factory=dict)        # {"model", "input_per_1m", "output_per_1m", "source"}

    def __post_init__(self) -> None:
        self.lock = threading.RLock()
        self._series: dict[str, deque[tuple[float, float]]] = defaultdict(lambda: deque(maxlen=20000))
        self._events: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=50000))
        self._glosses: deque[tuple[float, str]] = deque(maxlen=2000)
        self._attempts: deque[list[tuple[str, str]]] = deque(maxlen=100)   # mỗi lần thử LLM: [(loại lỗi, nhóm)]
        self._sentences: deque[dict[str, Any]] = deque(maxlen=2000)
        self.totals: Counter[str] = Counter()
        self.error_types: Counter[str] = Counter()
        self.fallback_streak = 0
        self.client: dict[str, Any] = {}
        self.labels: dict[str, Any] = {}
        self.history: deque[dict[str, Any]] = deque(maxlen=int(self.config.dashboard.history_s))
        self.daily = DailyUsage(self.state_path, self.today)
        self.engine = AlertEngine(self.config.alerts, self.alert_log, wall=self.wall)
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self.engine.on_change = self._notify
        self._last_eval = -1e9
        self.started = self.clock()

    # ---- nhãn chung (phiên bản, backend LLM, mức xác thực, cấu hình frame) -------------------------------
    def set_labels(self, labels: Mapping[str, Any]) -> None:
        with self.lock:
            self.labels = dict(labels)
            self.engine.labels = {k: v for k, v in labels.items() if isinstance(v, (str, int, float, bool))}

    def _notify(self, rec: dict[str, Any]) -> None:
        for fn in list(self.listeners):
            try:
                fn(rec)
            except Exception:  # noqa: BLE001 - người nghe hỏng không được làm hỏng pipeline
                pass

    # ---- ghi sự kiện ----------------------------------------------------------------------------------
    def _add(self, name: str, value: float, now: float) -> None:
        self._series[name].append((now, float(value)))

    def _event(self, name: str, now: float, n: int = 1) -> None:
        q = self._events[name]
        for _ in range(n):
            q.append(now)
        self.totals[name] += n

    def frame_received(self, dropped_previous: bool) -> None:
        now = self.clock()
        with self.lock:
            self._event("frames_received", now)
            if dropped_previous:
                self._event("frames_dropped", now)

    def decode_error(self) -> None:
        with self.lock:
            self._event("decode_errors", self.clock())

    def frame_done(self, tl: FrameTimeline) -> None:
        now = self.clock()
        with self.lock:
            self._event("frames_processed", now)
            for k, v in tl.stages_ms().items():
                self._add(f"stage.{k}", v, now)
            self._add("frame_e2e_ms", tl.total_ms, now)
            if not tl.valid:
                self._event("keypoint_rejected", now)
            if now - self._last_eval >= self.config.dashboard.eval_interval_s:
                self._last_eval = now
                self.engine.evaluate(self, now, only=(LatencyRule, RatioRule))

    def client_stats(self, stats: Mapping[str, Any]) -> None:
        now = self.clock()
        with self.lock:
            self.client = {k: v for k, v in stats.items() if isinstance(v, (int, float, str)) or v is None}
            for key, name in (("e2e_ms_p95", "client_e2e_ms"), ("e2e_ms_p50", "client_e2e_p50_ms")):
                v = stats.get(key)
                if isinstance(v, (int, float)) and v >= 0:
                    self._add(name, v, now)

    def gloss(self, gloss: str) -> None:
        now = self.clock()
        with self.lock:
            self._glosses.append((now, gloss))
            self._event("glosses", now)
            self.engine.evaluate(self, now, only=(GlossRepeatRule,))

    def sentence(self, res: ComposeResult, e2e_ms: float, end_reason: str = "") -> None:
        now = self.clock()
        with self.lock:
            self._event("sentences", now)
            self._event(f"source.{res.source}", now)
            counts = res.error_counts()
            rec = {"t": now, "source": res.source, "attempts": res.attempts, "retries": res.retries,
                   "first_pass_ok": res.first_pass_ok, "tokens_in": res.input_tokens, "tokens_out": res.output_tokens,
                   "cost_usd": res.cost_usd, "e2e_ms": e2e_ms, "compose_ms": res.latency_ms, "end_reason": end_reason,
                   **{f"err_{k}": v for k, v in counts.items()}}
            self._sentences.append(rec)
            self._add("sentence_e2e_ms", e2e_ms, now)
            self._add("compose_ms", res.latency_ms, now)
            for c in res.calls:
                self._add("llm_attempt_ms", c.latency_ms, now)
            if res.calls or counts["call"]:
                self._add("retries_per_sentence", res.retries, now)
            for _, typ, _, _ in res.errors:
                self.error_types[typ] += 1
            # lần thử LLM, theo thứ tự (cho quy tắc "cùng một lỗi lặp N lần liên tiếp")
            by_attempt: dict[int, list[tuple[str, str]]] = defaultdict(list)
            from backend.schemas.translation import error_category

            for attempt, typ, _, _ in res.errors:
                by_attempt[attempt].append((typ, error_category(typ)))
            n_attempts = max([len(res.calls), *by_attempt.keys()]) if (res.calls or by_attempt) else 0
            for a in range(1, n_attempts + 1):
                self._attempts.append(by_attempt.get(a, []))
            if res.source == "fallback":
                self.fallback_streak += 1
            elif res.source == "llm":
                self.fallback_streak = 0
            if res.input_tokens or res.output_tokens:
                self.daily.add(res.input_tokens, res.output_tokens, res.cost_usd)
            self.engine.evaluate(self, now, only=(ConsecutiveErrorRule, WindowMeanRule, StreakRule, DailyTokensRule,
                                                  LatencyRule))

    def tick(self, totals: Mapping[str, Any] | None = None) -> None:
        """Gọi mỗi giây (máy chủ live): đánh giá mọi quy tắc, ghi một điểm lịch sử cho biểu đồ."""
        now = self.clock()
        with self.lock:
            self._prune(now)
            self.engine.evaluate(self, now)
            mp = self.values("stage.mediapipe", 10, now)
            e2e = self.values("frame_e2e_ms", 10, now)
            rec = self.count("frames_received", 10, now)
            self.history.append({
                "t": round(now - self.started, 1), "fps_processed": round(self.rate("frames_processed", 3, now), 1),
                "frame_e2e_p95": round(stat(e2e, "p95"), 1) if e2e else None,
                "mediapipe_p50": round(stat(mp, "p50"), 1) if mp else None,
                "drop_rate": round(self.count("frames_dropped", 10, now) / rec, 3) if rec else None,
                "client_e2e_p95": self.client.get("e2e_ms_p95"),
                "alerts": len(self.engine.active),
            })

    # ---- truy vấn (gọi khi đã giữ lock) ----------------------------------------------------------------
    def values(self, name: str, window_s: float, now: float | None = None) -> list[float]:
        now = self.clock() if now is None else now
        lo = now - window_s
        return [v for t, v in self._series.get(name, ()) if t >= lo]

    def count(self, name: str, window_s: float, now: float | None = None) -> int:
        now = self.clock() if now is None else now
        lo = now - window_s
        q = self._events.get(name, ())
        return sum(1 for t in q if t >= lo)

    def rate(self, name: str, window_s: float, now: float | None = None) -> float:
        now = self.clock() if now is None else now
        lo = now - window_s
        ts = [t for t in self._events.get(name, ()) if t >= lo]
        if len(ts) < 2:
            return 0.0
        return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-6)

    def error_streak(self, categories: Iterable[str]) -> tuple[str | None, int]:
        """Loại lỗi xuất hiện ở NHIỀU lần thử LLM liên tiếp gần nhất nhất (chỉ xét nhóm `categories`)."""
        cats = set(categories)
        common: set[str] | None = None
        n = 0
        for errs in reversed(self._attempts):
            types = {t for t, c in errs if c in cats}
            nxt = types if common is None else common & types
            if not nxt:
                break
            common, n = nxt, n + 1
        if n == 0 or not common:
            return None, 0
        return sorted(common)[0], n

    def top_gloss(self, window_s: float, now: float | None = None) -> tuple[str | None, int]:
        now = self.clock() if now is None else now
        c = Counter(g for t, g in self._glosses if t >= now - window_s)
        if not c:
            return None, 0
        g, n = c.most_common(1)[0]
        return g, n

    def _prune(self, now: float) -> None:
        lo = now - RETENTION_S
        for q in list(self._series.values()):
            while q and q[0][0] < lo:
                q.popleft()
        for e in list(self._events.values()):
            while e and e[0] < lo:
                e.popleft()

    # ---- dashboard ------------------------------------------------------------------------------------
    def snapshot(self, window_s: float | None = None) -> dict[str, Any]:
        w = window_s or self.config.dashboard.window_s
        now = self.clock()
        with self.lock:
            def lat(name: str) -> dict[str, float] | None:
                xs = self.values(name, w, now)
                return {"p50": round(stat(xs, "p50"), 2), "p95": round(stat(xs, "p95"), 2), "n": len(xs)} if xs else None

            from backend.live.pipeline import STAGES

            latency = {k: lat(k) for k in LATENCY_KEYS}
            stages = {k: lat(f"stage.{k}") for k in STAGES}
            received = self.count("frames_received", w, now)
            dropped = self.count("frames_dropped", w, now)
            sents = [s for s in self._sentences if s["t"] >= now - w]
            llm = [s for s in sents if s["attempts"] > 0 or s["err_call"]]
            multi = [s for s in sents if s["source"] != "single"]
            fp = [s["first_pass_ok"] for s in llm if s["first_pass_ok"] is not None]
            tok_in = sum(s["tokens_in"] for s in sents)
            tok_out = sum(s["tokens_out"] for s in sents)
            cost = sum(s["cost_usd"] for s in sents)
            sources = Counter(s["source"] for s in sents)
            return {
                "window_s": w, "uptime_s": round(now - self.started, 1),
                "now": self.wall().isoformat(timespec="seconds"), "labels": self.labels,
                "latency": latency, "stages": stages,
                "fps": {"processed": round(self.rate("frames_processed", 3, now), 1),
                        "received": round(self.rate("frames_received", 3, now), 1),
                        "client_camera": self.client.get("fps_camera"), "client_sent": self.client.get("fps_sent")},
                "frames": {"received": received, "dropped": dropped, "processed": self.count("frames_processed", w, now),
                           "drop_rate": round(dropped / received, 4) if received else None,
                           "browser_skipped": self.client.get("skipped"),
                           "decode_errors": self.count("decode_errors", w, now),
                           "keypoint_rejected": self.count("keypoint_rejected", w, now),
                           "totals": {k: self.totals[k] for k in ("frames_received", "frames_dropped", "frames_processed")}},
                "compose": {
                    "sentences": len(sents), "llm_sentences": len(llm), "sources": dict(sources),
                    "first_pass_rate": round(sum(fp) / len(fp), 4) if fp else None,
                    "retries_total": sum(s["retries"] for s in llm),
                    "retries_per_sentence": round(sum(s["retries"] for s in llm) / len(llm), 3) if llm else None,
                    "errors": {k: sum(s[f"err_{k}"] for s in sents) for k in ("format", "semantic", "call")},
                    "error_types": dict(self.error_types.most_common(10)),
                    "fallback_rate": round(sources.get("fallback", 0) / len(sents), 4) if sents else None,
                    "cache_hit_rate": round(sources.get("cache", 0) / len(multi), 4) if multi else None,
                    "fallback_streak": self.fallback_streak,
                },
                "tokens": {
                    "input": tok_in, "output": tok_out, "cost_usd": round(cost, 6),
                    "per_sentence": ({"input": round(tok_in / len(sents), 1), "output": round(tok_out / len(sents), 1),
                                      "cost_usd": round(cost / len(sents), 8)} if sents else None),
                    "per_llm_sentence": ({"input": round(tok_in / len(llm), 1), "output": round(tok_out / len(llm), 1),
                                          "cost_usd": round(cost / len(llm), 8)} if llm else None),
                    "today": self.daily.today_summary(), "price": dict(self.price),
                },
                "alerts": self.engine.snapshot(),
                "history": list(self.history),
                "client": self.client,
            }


def load_monitor(settings: Any, price: Mapping[str, Any] | None = None) -> Monitor:
    from backend.observability.config import load_monitoring_config

    return Monitor(load_monitoring_config(settings.monitoring_config_path), alert_log=settings.alert_log_path,
                   state_path=settings.monitor_state_path, price=price or {})
