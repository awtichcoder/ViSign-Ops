"""So canary với stable (GĐ6). Thuần logic, đồng hồ truyền vào, để test được từng ngưỡng.

Chỉ số mỗi phiên bản, trên cửa sổ trượt `window_s`:
- pass schema lần đầu  = câu có gọi LLM mà lần thử 1 hợp lệ / câu có gọi LLM (lần 1 lỗi mạng không tính);
- tỷ lệ lỗi            = câu cần LLM nhưng phải fallback (hết retry, lỗi gọi API) hoặc ghép câu ném lỗi / câu cần LLM;
- độ trễ p95 frame     = backend nhận frame -> gửi xong tin keypoints;
- độ trễ p95 câu       = kết thúc câu -> có câu (ghép câu, gồm mọi lần gọi LLM);
- gloss mỗi frame      = số gloss phát ra / số frame đã xử lý. Chỉ bắt được mô hình GẦN NHƯ KHÔNG RA gloss: mô hình ra đủ
  gloss nhưng sai thì máy chủ không biết (không có nhãn), phải chặn ở cổng phát hành (backend/release/gate.py).
Câu 1 gloss và câu trúng cache không gọi LLM nên không vào hai tỷ lệ đầu.

Rollback khi vi phạm MỘT ngưỡng, nhưng mỗi ngưỡng chỉ được xét khi CẢ HAI bên đủ cỡ mẫu tối thiểu của nó và đủ số
phiên tối thiểu (`min_sessions`). Ngưỡng độ trễ còn cần phần vượt lớn hơn sai số đo tính theo phiên.
"""

from __future__ import annotations

import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from backend.release.config import RollbackConfig


@dataclass(frozen=True)
class SentenceObs:
    t: float
    needs_llm: bool                 # source llm/fallback (đã gọi hoặc cố gọi LLM)
    first_pass_ok: bool | None      # None: không có lần thử 1 hợp lệ để chấm (single, cache, lỗi mạng lần 1)
    error: bool
    retries: int
    e2e_ms: float
    sid: str = ""                   # phiên (sai số đo độ trễ tính theo phiên)


def _p(xs: list[float], q: float) -> float | None:
    return float(np.percentile(xs, q)) if xs else None


# ---- sai số đo của p95 độ trễ, tính theo PHIÊN ----------------------------------------------------------------------
# Frame trong một phiên không độc lập (một đợt CPU bận làm chậm cả chục frame liền), nên vài nghìn frame từ 5-6 phiên
# chỉ mang thông tin của 5-6 phiên. Bootstrap chọn lại phiên (không chọn lại frame) cho biết phần vượt ngưỡng có lớn
# hơn dao động giữa các phiên hay không.
HIST_BIN_MS, HIST_BINS = 2.0, 1500                  # 0..3000 ms, ô cuối gom phần vượt


def session_hist(values: list[tuple[str, float]]) -> np.ndarray:
    """[(phiên, ms)] -> histogram [phiên x ô]."""
    if not values:
        return np.zeros((0, HIST_BINS))
    sids = {s: i for i, s in enumerate(dict.fromkeys(s for s, _ in values))}
    row = np.fromiter((sids[s] for s, _ in values), dtype=np.int64, count=len(values))
    col = np.clip(np.fromiter((v for _, v in values), dtype=np.float64, count=len(values)) / HIST_BIN_MS,
                  0, HIST_BINS - 1).astype(np.int64)
    return np.bincount(row * HIST_BINS + col, minlength=len(sids) * HIST_BINS).reshape(len(sids), HIST_BINS)


def hist_p95(h: np.ndarray) -> np.ndarray:
    """p95 theo trục cuối của histogram (đã gộp phiên)."""
    c = np.cumsum(h, axis=-1)
    return (np.argmax(c >= 0.95 * c[..., -1:], axis=-1) + 0.5) * HIST_BIN_MS


def p95_excess_boot(stable: np.ndarray, canary: np.ndarray, ratio: float, abs_ms: float, n_boot: int = 400,
                    seed: int = 0) -> np.ndarray:
    """Bootstrap theo phiên của phần canary vượt giới hạn: p95_c - max(p95_s * ratio, p95_s + abs_ms)."""
    rng = np.random.default_rng(seed)

    def boot(h: np.ndarray) -> np.ndarray:
        n = len(h)
        w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
        return hist_p95(w.astype(np.float64) @ h.astype(np.float64))

    s, c = boot(stable), boot(canary)
    return c - np.maximum(s * ratio, s + abs_ms)


def p95_excess_lower(stable: np.ndarray, canary: np.ndarray, ratio: float, abs_ms: float, confidence: float) -> float:
    """Cận dưới (một phía, mức `confidence`) của phần vượt. > 0: vượt ngưỡng thật; <= 0: còn trong sai số đo."""
    return float(np.quantile(p95_excess_boot(stable, canary, ratio, abs_ms), 1 - confidence))


@dataclass
class VersionStats:
    window_s: float = 900.0
    frames: deque[tuple[float, float, str]] = field(default_factory=lambda: deque(maxlen=200_000))
    sentences: deque[SentenceObs] = field(default_factory=lambda: deque(maxlen=50_000))
    glosses: deque[tuple[float, float, str]] = field(default_factory=lambda: deque(maxlen=50_000))
    sessions: dict[str, float] = field(default_factory=dict)        # phiên -> lúc bắt đầu
    active: set[str] = field(default_factory=set)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def session(self, sid: str, now: float) -> None:
        with self._lock:
            self.sessions[sid] = now
            self.active.add(sid)

    def session_end(self, sid: str) -> None:
        with self._lock:
            self.active.discard(sid)

    def frame(self, now: float, ms: float, sid: str = "") -> None:
        self.frames.append((now, ms, sid))

    def sentence(self, obs: SentenceObs) -> None:
        self.sentences.append(obs)

    def gloss(self, now: float, confidence: float, sid: str = "") -> None:
        self.glosses.append((now, confidence, sid))

    def latency_hist(self, key: str, now: float) -> np.ndarray:
        """Histogram độ trễ theo phiên: key = frame_p95_ms | sentence_p95_ms."""
        lo = now - self.window_s
        if key == "frame_p95_ms":
            return session_hist([(sid, ms) for t, ms, sid in list(self.frames) if t >= lo])
        return session_hist([(s.sid, s.e2e_ms) for s in list(self.sentences) if s.t >= lo])

    def summary(self, now: float) -> dict[str, Any]:
        lo = now - self.window_s
        with self._lock:
            sessions = sum(1 for sid, t in self.sessions.items() if t >= lo or sid in self.active)
            active = len(self.active)
        frames = [ms for t, ms, _ in list(self.frames) if t >= lo]
        sents = [s for s in list(self.sentences) if s.t >= lo]
        llm = [s for s in sents if s.needs_llm]
        fp = [s.first_pass_ok for s in llm if s.first_pass_ok is not None]
        gl = [c for t, c, _ in list(self.glosses) if t >= lo]
        return {
            "sessions": sessions, "sessions_active": active,
            "frames": len(frames), "frame_p50_ms": _p(frames, 50), "frame_p95_ms": _p(frames, 95),
            "sentences": len(sents), "llm_sentences": len(llm), "first_pass_n": len(fp),
            "first_pass_rate": (sum(fp) / len(fp)) if fp else None,
            "error_rate": (sum(s.error for s in llm) / len(llm)) if llm else None,
            "errors": sum(s.error for s in llm),
            "retries_per_llm_sentence": (sum(s.retries for s in llm) / len(llm)) if llm else None,
            "sentence_p95_ms": _p([s.e2e_ms for s in sents], 95),
            "gloss_per_frame": (len(gl) / len(frames)) if frames else None,
            "glosses": len(gl), "glosses_per_session": (len(gl) / sessions) if sessions else None,
            "gloss_confidence_mean": float(np.mean(gl)) if gl else None,
        }


def compare(cfg: RollbackConfig, st: dict[str, Any], ca: dict[str, Any],
            excess_lower: Callable[[str], float] | None = None) -> list[dict[str, Any]]:
    """Mỗi ngưỡng -> {rule, sufficient, violated, within_noise, stable, canary, limit, need}.

    excess_lower(tên chỉ số p95) -> cận dưới của phần vượt ngưỡng độ trễ (xem `p95_excess_lower`). Chỉ gọi khi p95 đã
    vượt ngưỡng và đủ mẫu, nên lúc bình thường không tốn gì. None: bỏ điều kiện sai số đo."""
    sessions_ok = st["sessions"] >= cfg.min_sessions and ca["sessions"] >= cfg.min_sessions
    out: list[dict[str, Any]] = []

    def add(rule: str, n_key: str, need: int, sv: float | None, cv: float | None, limit: float | None,
            violated: bool, text: str, noise_key: str | None = None) -> None:
        sufficient = sessions_ok and st[n_key] >= need and ca[n_key] >= need and sv is not None and cv is not None
        over = bool(sufficient and violated)
        noisy = over and noise_key is not None and excess_lower is not None and excess_lower(noise_key) <= 0
        out.append({"rule": rule, "sufficient": sufficient, "violated": over and not noisy, "within_noise": noisy,
                    "stable": sv, "canary": cv, "limit": limit, "text": text,
                    "need": {"per_side": need, "stable": st[n_key], "canary": ca[n_key],
                             "sessions": cfg.min_sessions, "sessions_stable": st["sessions"],
                             "sessions_canary": ca["sessions"]}})

    sv, cv = st["first_pass_rate"], ca["first_pass_rate"]
    lim = None if sv is None else sv - cfg.first_pass_drop_pp / 100
    add("first_pass", "first_pass_n", cfg.min_llm_sentences, sv, cv, lim,
        sv is not None and cv is not None and (sv - cv) * 100 > cfg.first_pass_drop_pp,
        f"pass schema lần đầu thấp hơn stable > {cfg.first_pass_drop_pp:g} điểm %")
    for rule, key, n_key, need in (("latency_frame_p95", "frame_p95_ms", "frames", cfg.min_frames),
                                   ("latency_sentence_p95", "sentence_p95_ms", "sentences", cfg.min_sentences_latency)):
        sv, cv = st[key], ca[key]
        lim = None if sv is None else max(sv * cfg.latency_p95_ratio, sv + cfg.latency_min_abs_ms)
        add(rule, n_key, need, sv, cv, lim, sv is not None and cv is not None and cv > lim,
            f"p95 cao hơn stable > {cfg.latency_p95_ratio - 1:.0%} (và > {cfg.latency_min_abs_ms:g} ms, lớn hơn sai số đo)", noise_key=key)
    sv, cv = st["error_rate"], ca["error_rate"]
    lim = None if sv is None else cfg.error_rate_ratio * max(sv, cfg.error_rate_floor)
    add("error_rate", "llm_sentences", cfg.min_llm_sentences, sv, cv, lim,
        sv is not None and cv is not None and cv > lim,
        f"tỷ lệ lỗi cao hơn stable > {cfg.error_rate_ratio:g} lần (sàn {cfg.error_rate_floor:.0%})")
    if cfg.gloss_rate_ratio > 0:
        sv, cv = st.get("gloss_per_frame"), ca.get("gloss_per_frame")
        lim = None if sv is None else sv * cfg.gloss_rate_ratio
        add("gloss_rate", "frames", cfg.min_frames_gloss, sv, cv, lim,
            sv is not None and cv is not None and cv < lim,
            f"số gloss mỗi frame thấp hơn {cfg.gloss_rate_ratio:g} lần stable (mô hình gần như không ra gloss)")
    return out


__all__ = ["SentenceObs", "VersionStats", "compare", "hist_p95", "p95_excess_boot", "p95_excess_lower", "session_hist"]
