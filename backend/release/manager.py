"""Quản lý phiên bản (GĐ6): router canary theo phiên, so sánh với stable, rollback tự động/thủ công.

- Router: phiên mới vào canary nếu hash(mã phiên) rơi vào `canary_percent`%. Phiên bản chọn MỘT lần lúc mở phiên,
  phiên giữ nguyên phiên bản tới khi đóng (kể cả khi canary bị rollback giữa chừng: chỉ phiên MỚI về stable).
- Rollback (tự động khi `compare` báo vi phạm, hoặc thủ công qua CLI/dashboard): tắt canary, ghi một dòng JSON vào
  ROLLBACK_LOG_PATH (thời điểm, lý do, chỉ số hai bên) và lưu trạng thái vào RELEASE_STATE_PATH, để khởi động lại
  máy chủ không bật lại canary vừa bị rollback. Đổi bộ canary trong releases.toml (gói/prompt/schema khác) = canary
  mới, trạng thái cũ không áp dụng.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.release.config import ReleaseConfig, VersionName, VersionSpec
from backend.release.gate import GateStatus
from backend.release.judge import SentenceObs, VersionStats, compare, p95_excess_lower

log = logging.getLogger("visign.release")


@dataclass
class Version:
    name: VersionName
    spec: VersionSpec
    predictor: Any
    composer: Any

    @property
    def model(self) -> str:
        return str(self.predictor.config.version)

    @property
    def id(self) -> str:
        return f"{self.model}+prompt-{self.composer.prompt_version}+schema-{self.composer.schema_version}"

    def labels(self) -> dict[str, Any]:
        """Nhãn phiên bản gắn vào span gốc (span con thừa hưởng) và dòng log."""
        return {"release.name": self.name, "visign.version": self.id, "visign.version.model": self.model,
                "visign.version.prompt": self.composer.prompt_version,
                "visign.version.schema": self.composer.schema_version}


def bucket(session_id: str) -> float:
    """Mã phiên -> số trong [0, 100), cố định cho mỗi mã."""
    return int(hashlib.sha256(session_id.encode()).hexdigest()[:8], 16) % 10_000 / 100


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ReleaseManager:
    def __init__(self, cfg: ReleaseConfig, versions: dict[str, Version], state_path: Path | None = None,
                 log_path: Path | None = None, clock: Callable[[], float] = time.monotonic,
                 gate: GateStatus | None = None) -> None:
        self.cfg = cfg
        client = getattr(versions["stable"].composer, "client", None)
        self.llm_backend = str(getattr(client, "backend_kind", "mock"))
        self.rollback_cfg = cfg.rollback.for_backend(self.llm_backend)      # LLM thật: cỡ mẫu theo câu lớn hơn
        self.versions = versions
        self.gate = gate                    # kết quả cổng phát hành; None = canary không bật (hoặc test bỏ cổng)
        self.state_path, self.log_path = state_path, log_path
        self.clock = clock
        self.stats: dict[str, VersionStats] = {n: VersionStats(cfg.rollback.window_s) for n in ("stable", "canary")}
        self.sessions_total = {"stable": 0, "canary": 0}
        self.canary_percent = cfg.router.canary_percent
        self.rollbacks: list[dict[str, Any]] = self._read_log_tail()
        self.listeners: list[Callable[[dict[str, Any]], None]] = []
        self._lock = threading.RLock()
        self._last_check = -1e18
        spec = cfg.canary if "canary" in versions else None
        self.fingerprint = spec.fingerprint() if spec else None
        state = self._read_state()
        self.canary_enabled = spec is not None and not (
            state.get("fingerprint") == self.fingerprint and state.get("canary_enabled") is False)
        self.canary_started = self.clock() if self.canary_enabled else None
        self.canary_started_iso = _now_iso() if self.canary_enabled else None
        self.last_checks: list[dict[str, Any]] = []
        if spec is not None and not self.canary_enabled:
            log.warning("canary %s đã bị rollback trước đó (%s): mọi phiên mới vào stable", versions["canary"].id,
                        state.get("reason"))

    # ---- router ------------------------------------------------------------------------------------
    def assign(self, session_id: str) -> Version:
        with self._lock:
            name: VersionName = ("canary" if self.canary_enabled and bucket(session_id) < self.canary_percent
                                 else "stable")
            self.sessions_total[name] += 1
        self.stats[name].session(session_id, self.clock())
        return self.versions[name]

    def end_session(self, session_id: str, name: str) -> None:
        self.stats[name].session_end(session_id)

    # ---- quan sát (gọi từ luồng của phiên) ------------------------------------------------------------
    def observe_frame(self, name: str, total_ms: float, session_id: str = "") -> None:
        self.stats[name].frame(self.clock(), total_ms, session_id)

    def observe_gloss(self, name: str, confidence: float, session_id: str = "") -> None:
        self.stats[name].gloss(self.clock(), confidence, session_id)

    def observe_sentence(self, name: str, res: Any | None, e2e_ms: float, session_id: str = "") -> None:
        """res = ComposeResult; None = ghép câu ném lỗi (tính là lỗi)."""
        if res is None:
            obs = SentenceObs(self.clock(), True, None, True, 0, e2e_ms, session_id)
        else:
            needs = res.source in ("llm", "fallback")
            obs = SentenceObs(self.clock(), needs, res.first_pass_ok, res.source == "fallback", res.retries, e2e_ms,
                              session_id)
        self.stats[name].sentence(obs)

    # ---- đánh giá + rollback ------------------------------------------------------------------------
    def summaries(self) -> dict[str, dict[str, Any]]:
        now = self.clock()
        return {n: self.stats[n].summary(now) for n in ("stable", "canary")}

    def compare(self, sums: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
        cfg, now = self.rollback_cfg, self.clock()

        def excess_lower(key: str) -> float:
            return p95_excess_lower(self.stats["stable"].latency_hist(key, now), self.stats["canary"].latency_hist(key, now),
                                    cfg.latency_p95_ratio, cfg.latency_min_abs_ms, cfg.latency_confidence)

        return compare(cfg, sums["stable"], sums["canary"], excess_lower if cfg.latency_confidence > 0 else None)

    def check(self, force: bool = False) -> dict[str, Any] | None:
        """Gọi định kỳ (mỗi phiên gọi ở nhịp tick; tự giới hạn `check_interval_s`). Trả bản ghi nếu vừa rollback."""
        now = self.clock()
        with self._lock:
            if not force and now - self._last_check < self.cfg.rollback.check_interval_s:
                return None
            self._last_check = now
            if not self.canary_enabled:
                return None
            sums = self.summaries()
            checks = self.compare(sums)
            self.last_checks = checks
            bad = [c for c in checks if c["violated"]]
            if not bad or not self.cfg.rollback.auto:
                return None
            reason = "; ".join(f"{c['rule']}: canary {_fmt(c['canary'])} so với stable {_fmt(c['stable'])} "
                               f"(giới hạn {_fmt(c['limit'])})" for c in bad)
            return self._rollback(reason, "auto", sums, checks)

    def rollback(self, reason: str, kind: str = "manual") -> dict[str, Any]:
        with self._lock:
            if not self.canary_enabled:
                raise ValueError("không có canary đang chạy để rollback")
            sums = self.summaries()
            return self._rollback(reason or "thủ công", kind, sums, self.compare(sums))

    def resume(self, reason: str) -> dict[str, Any]:
        """Bật lại canary (thủ công, sau khi đã sửa/xem xét). Số liệu canary cũ bị xóa."""
        with self._lock:
            if "canary" not in self.versions or self.cfg.canary is None:
                if self.gate is not None and not self.gate.allowed:
                    raise ValueError(f"canary bị chặn ở cổng phát hành: {self.gate.reason}")
                raise ValueError("releases.toml không có canary đang bật")
            if self.canary_enabled:
                raise ValueError("canary đang chạy")
            self.canary_enabled = True
            self.canary_started, self.canary_started_iso = self.clock(), _now_iso()
            self.stats["canary"] = VersionStats(self.cfg.rollback.window_s)
            rec = {"ts": _now_iso(), "event": "resume", "kind": "manual", "reason": reason or "thủ công",
                   "versions": self.version_ids()}
            self._write_state()
            self._append_log(rec)
            return rec

    def _rollback(self, reason: str, kind: str, sums: dict[str, Any], checks: list[dict[str, Any]]) -> dict[str, Any]:
        now = self.clock()
        self.canary_enabled = False
        rec = {
            "ts": _now_iso(), "event": "rollback", "kind": kind, "reason": reason,
            "versions": self.version_ids(),
            "canary_started": self.canary_started_iso,
            "seconds_since_canary_start": None if self.canary_started is None else round(now - self.canary_started, 2),
            "canary_sessions_total": self.sessions_total["canary"],
            "canary_sessions_active": sums["canary"]["sessions_active"],
            "metrics": sums,
            "checks": [{k: c[k] for k in ("rule", "sufficient", "violated", "within_noise", "stable", "canary", "limit")}
                       for c in checks],
        }
        self._write_state(reason)
        self._append_log(rec)
        log.warning(json.dumps({"event": "rollback", "kind": kind, "reason": reason}, ensure_ascii=False))
        return rec

    # ---- trạng thái / nhật ký -------------------------------------------------------------------------
    def version_ids(self) -> dict[str, str]:
        return {n: v.id for n, v in self.versions.items()}

    def status(self) -> dict[str, Any]:
        with self._lock:
            sums = self.summaries()
            checks = self.compare(sums) if "canary" in self.versions else []
            return {
                "versions": {n: {**v.labels(), "bundle": v.spec.bundle, "note": v.spec.note}
                             for n, v in self.versions.items()},
                "canary_configured": "canary" in self.versions,
                "canary_enabled": self.canary_enabled, "canary_percent": self.canary_percent,
                "canary_started": self.canary_started_iso,
                "seconds_since_canary_start": (None if self.canary_started is None or not self.canary_enabled
                                               else round(self.clock() - self.canary_started, 1)),
                "sessions_total": dict(self.sessions_total),
                "metrics": sums, "checks": checks,
                "gate": None if self.gate is None else self.gate.model_dump(),
                "rollback_config": self.rollback_cfg.model_dump(), "llm_backend": self.llm_backend,
                "rollbacks": self.rollbacks[-20:],
            }

    def _read_state(self) -> dict[str, Any]:
        if self.state_path is None or not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            log.warning("không đọc được %s: coi như chưa có trạng thái", self.state_path)
            return {}

    def _write_state(self, reason: str | None = None) -> None:
        if self.state_path is None:
            return
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps({
            "fingerprint": self.fingerprint, "canary_enabled": self.canary_enabled, "reason": reason,
            "canary": self.versions["canary"].id if "canary" in self.versions else None, "ts": _now_iso(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")

    def _append_log(self, rec: dict[str, Any]) -> None:
        self.rollbacks.append(rec)
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        for fn in list(self.listeners):
            try:
                fn(rec)
            except Exception:  # noqa: BLE001
                log.exception("listener rollback lỗi")

    def _read_log_tail(self, n: int = 20) -> list[dict[str, Any]]:
        if self.log_path is None or not self.log_path.exists():
            return []
        out = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines()[-n:]:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.4f}" if 0 < v < 0.1 else f"{v:.3f}" if v < 10 else f"{v:.0f}"
    return str(v)


__all__ = ["ReleaseManager", "Version", "bucket"]
