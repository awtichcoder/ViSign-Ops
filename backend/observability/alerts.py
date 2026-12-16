"""Đánh giá quy tắc cảnh báo (monitoring.toml) trên số liệu của Monitor.

Mỗi quy tắc là một điều kiện có trạng thái: BẬT khi điều kiện chuyển sang đúng, TẮT (resolved) khi hết đúng.
Mỗi lần chuyển trạng thái ghi một dòng JSON vào ALERT_LOG_PATH và lưu trong bộ nhớ cho dashboard. Bản ghi trong bộ
nhớ có thêm `t_mono` (time.monotonic lúc bật) để kịch bản bơm lỗi đo thời gian từ lúc lỗi xuất hiện đến lúc cảnh báo bật.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from backend.observability.config import (
    AlertRule,
    ConsecutiveErrorRule,
    DailyTokensRule,
    GlossRepeatRule,
    LatencyRule,
    RatioRule,
    StreakRule,
    WindowMeanRule,
)

if TYPE_CHECKING:
    from backend.observability.monitor import Monitor


@dataclass
class Evaluation:
    firing: bool
    value: float | None = None
    detail: str = ""
    # False khi chưa đủ mẫu tối thiểu: KHÔNG được bật cảnh báo, nhưng cảnh báo đang bật chỉ tắt khi số liệu hiện có
    # đã hết vượt ngưỡng (hoặc cửa sổ trống). Tránh bật/tắt liên tục khi số mẫu dao động quanh min_samples (FPS thấp).
    sufficient: bool = True


def evaluate(rule: AlertRule, m: Monitor, now: float) -> Evaluation:
    """Điều kiện của một quy tắc tại thời điểm `now` (time.monotonic). Gọi khi đã giữ m.lock."""
    if isinstance(rule, LatencyRule):
        xs = m.values(rule.metric, rule.window_s, now)
        if not xs:
            return Evaluation(False, None, f"0/{rule.min_samples} mẫu")
        v = stat(xs, rule.stat)
        return Evaluation(v > rule.threshold, v, f"{rule.stat} {v:.0f} ms trên {len(xs)} mẫu",
                          sufficient=len(xs) >= rule.min_samples)
    if isinstance(rule, RatioRule):
        den = m.count(rule.denominator, rule.window_s, now)
        if den == 0:
            return Evaluation(False, None, f"0/{rule.min_denominator} {rule.denominator}")
        num = m.count(rule.numerator, rule.window_s, now)
        v = num / den
        return Evaluation(v > rule.threshold, v, f"{num}/{den}", sufficient=den >= rule.min_denominator)
    if isinstance(rule, ConsecutiveErrorRule):
        typ, n = m.error_streak(rule.categories)
        return Evaluation(n >= rule.n, float(n), f"{typ} ×{n}" if typ else "")
    if isinstance(rule, WindowMeanRule):
        xs = m.values(rule.metric, rule.window_s, now)
        if not xs:
            return Evaluation(False, None, f"0/{rule.min_samples} mẫu")
        v = sum(xs) / len(xs)
        return Evaluation(v > rule.threshold, v, f"TB {v:.2f} trên {len(xs)} câu", sufficient=len(xs) >= rule.min_samples)
    if isinstance(rule, StreakRule):
        n = m.fallback_streak
        return Evaluation(n >= rule.n, float(n), f"{n} câu liên tiếp")
    if isinstance(rule, GlossRepeatRule):
        gloss, n = m.top_gloss(rule.window_s, now)
        return Evaluation(n > rule.n, float(n), f"«{gloss}» ×{n} trong {rule.window_s:g} s" if gloss else "")
    if isinstance(rule, DailyTokensRule):
        v = m.daily.today_tokens()
        return Evaluation(v > rule.threshold, float(v), f"{v} token hôm nay")
    raise TypeError(f"quy tắc không hỗ trợ: {rule!r}")


def stat(xs: list[float], name: str) -> float:
    s = sorted(xs)
    if name == "p50":
        return s[(len(s) - 1) // 2]
    if name == "p95":
        return s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    if name == "max":
        return s[-1]
    if name == "mean":
        return sum(s) / len(s)
    if name == "last":
        return xs[-1]
    raise ValueError(name)


@dataclass
class AlertEngine:
    rules: list[AlertRule]
    log_path: Path | None = None
    labels: dict[str, Any] = field(default_factory=dict)
    wall: Callable[[], datetime] = lambda: datetime.now(UTC)
    on_change: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        self.active: dict[str, dict[str, Any]] = {}
        self.events: deque[dict[str, Any]] = deque(maxlen=200)
        self.fired: dict[str, int] = {r.id: 0 for r in self.rules}
        self._lock = threading.Lock()
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def evaluate(self, m: Monitor, now: float, only: tuple[type, ...] | None = None) -> list[dict[str, Any]]:
        """Đánh giá các quy tắc (hoặc chỉ các loại `only`); -> các bản ghi chuyển trạng thái mới."""
        changes = []
        for rule in self.rules:
            if only is not None and not isinstance(rule, only):
                continue
            ev = evaluate(rule, m, now)
            was = rule.id in self.active
            if ev.firing and not was and ev.sufficient:
                changes.append(self._change(rule, "firing", ev, now))
            elif was and not ev.firing:
                a = self.active[rule.id]
                clear_since = a.setdefault("clear_since", now)
                if now - clear_since >= rule.resolve_after_s:
                    changes.append(self._change(rule, "resolved", ev, now))
                else:
                    a["value"], a["detail"] = ev.value, ev.detail
            elif was:
                a = self.active[rule.id]
                a.pop("clear_since", None)                  # lại vượt ngưỡng: đếm lại thời gian chờ tắt
                a["value"], a["detail"] = ev.value, ev.detail
        return changes

    def _change(self, rule: AlertRule, state: str, ev: Evaluation, now: float) -> dict[str, Any]:
        rec = {
            "ts": self.wall().isoformat(timespec="milliseconds"), "rule": rule.id, "state": state,
            "severity": rule.severity, "kind": rule.kind, "value": ev.value,
            "threshold": getattr(rule, "threshold", None) if hasattr(rule, "threshold") else getattr(rule, "n", None),
            "detail": ev.detail, "message": rule.description, **self.labels,
        }
        with self._lock:
            if state == "firing":
                self.fired[rule.id] = self.fired.get(rule.id, 0) + 1
                self.active[rule.id] = {**rec, "since_mono": now}
            else:
                started = self.active.pop(rule.id, {}).get("since_mono")
                if started is not None:
                    rec["duration_s"] = round(now - started, 2)
            if self.log_path is not None:
                with self.log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.events.appendleft({**rec, "t_mono": now})
        if self.on_change is not None:
            self.on_change(rec)
        return rec

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active": [{k: v for k, v in a.items() if k not in ("since_mono", "clear_since")}
                           for a in self.active.values()],
                "recent": [{k: v for k, v in e.items() if k != "t_mono"} for e in list(self.events)[:50]],
                "rules": [{"id": r.id, "kind": r.kind, "severity": r.severity, "description": r.description,
                           "fired": self.fired.get(r.id, 0), "active": r.id in self.active} for r in self.rules],
                "thresholds": {r.id: getattr(r, "threshold", None) if hasattr(r, "threshold") else getattr(r, "n", None)
                               for r in self.rules},
            }
