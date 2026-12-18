"""Bốn tool CHỈ ĐỌC của ObservantAI, phiên bản cho ViSign Ops (service `kind: visign_live`).

ObservantAI (repo của Khoa) giám sát service web theo hợp đồng: /health, /metrics Prometheus theo path, log JSON có
request_id. ViSign Ops là MỘT tiến trình xử lý luồng camera, không có request HTTP để đếm, nên số liệu đúng nằm ở
GET /api/monitor (độ trễ từng khâu, FPS, bỏ frame, ghép câu, token, cảnh báo) và nhật ký cảnh báo logs/alerts.jsonl.

File này giữ nguyên tên và hình dạng output của 4 tool bên ObservantAI (check_health, get_metrics, get_recent_logs,
get_overview) để agent không phải thêm tool mới: model 4B kém đi khi danh sách tool dài ra. Nguyên tắc giống bên
Khoa: CODE kết luận (stage_origin_hint), LLM chỉ diễn đạt lại; output gọn vì context chỉ 4096 token.

Chỉ phụ thuộc stdlib + httpx, không import gì từ backend/ để Khoa chép sang repo của mình hoặc gọi thẳng.
Hàm *_summary là hàm thuần (nhận dict, trả dict), test được không cần máy chủ; 4 hàm async (giống chữ ký bất đồng bộ
bên ObservantAI) chỉ lấy dữ liệu rồi gọi chúng.
"""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

SERVICE = "visign"
TOOL_HTTP_TIMEOUT_SECONDS = 5.0     # như bên ObservantAI: tool không được treo lâu hơn mức này
MAX_LOG_LINES = 30                  # trần số dòng trả cho LLM
LOG_WINDOW = 200                    # chỉ đọc 200 dòng cuối của alerts.jsonl
MAX_WINDOW_MINUTES = 15             # /api/monitor giữ lịch sử 10 phút, nhận window tối đa 900 s
LATENCY_KEYS = ("frame_e2e_ms", "client_e2e_ms", "sentence_e2e_ms", "llm_attempt_ms")
PIPELINE_STAGES = ("wait", "decode", "mediapipe", "validate", "features", "model", "ws_queue", "ws_send")
# Mức log của một dòng cảnh báo, để tham số level của get_recent_logs (info | warning | error) dùng được như cũ
LEVEL_OF = {("firing", "critical"): "error", ("firing", "warning"): "warning"}


async def _http_get(url: str, params: dict[str, Any] | None = None) -> httpx.Response:
    async with httpx.AsyncClient(timeout=TOOL_HTTP_TIMEOUT_SECONDS) as client:
        return await client.get(url, params=params)


def _window_s(minutes: int | None) -> float | None:
    return None if minutes is None else float(max(1, min(int(minutes), MAX_WINDOW_MINUTES)) * 60)


def _ms(stat: dict[str, Any] | None) -> dict[str, Any]:
    stat = stat or {}
    return {"p50": round(float(stat.get("p50") or 0), 1), "p95": round(float(stat.get("p95") or 0), 1),
            "n": int(stat.get("n") or 0)}


def _active(snap: dict[str, Any]) -> list[dict[str, Any]]:
    return list((snap.get("alerts") or {}).get("active") or [])


def _thresholds(snap: dict[str, Any]) -> dict[str, Any]:
    return dict((snap.get("alerts") or {}).get("thresholds") or {})


# ---------------------------------------------------------------------------
# Tool 1: check_health — GET /health (hợp đồng quan sát: status + checks)
# ---------------------------------------------------------------------------
def health_summary(status_code: int, latency_ms: float, body: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"service": SERVICE, "reachable": True, "status_code": status_code,
                           "latency_ms": round(latency_ms, 1)}
    if isinstance(body, dict):
        out.update({k: body[k] for k in ("status", "checks") if k in body})
    return out


async def check_health(base_url: str) -> dict[str, Any]:
    start = time.perf_counter()
    try:
        r = await _http_get(f"{base_url.rstrip('/')}/health")
    except httpx.HTTPError as exc:
        return {"service": SERVICE, "reachable": False, "error": type(exc).__name__}
    try:
        body = r.json()
    except ValueError:
        body = None
    return health_summary(r.status_code, (time.perf_counter() - start) * 1000, body)


# ---------------------------------------------------------------------------
# Tool 2: get_metrics — GET /api/monitor, rút gọn (bỏ history, recent, rules, labels, client)
# ---------------------------------------------------------------------------
def metrics_summary(snap: dict[str, Any]) -> dict[str, Any]:
    stages = {k: _ms((snap.get("stages") or {}).get(k)) for k in PIPELINE_STAGES if k in (snap.get("stages") or {})}
    slowest = max(stages, key=lambda k: stages[k]["p50"]) if stages else None
    frames = snap.get("frames") or {}
    fps = snap.get("fps") or {}
    comp = snap.get("compose") or {}
    today = (snap.get("tokens") or {}).get("today") or {}
    return {
        "service": SERVICE,
        "reachable": True,
        "window": f"{round(float(snap.get('window_s') or 0))} giây gần nhất",
        "note": "Độ trễ tính bằng ms. frame_e2e: backend nhận frame -> gửi xong keypoints; client_e2e: trình duyệt đo "
                "cả vòng; sentence_e2e: kết thúc câu -> có câu.",
        "session_active": bool(snap.get("session_active")),
        "latency_ms": {k: _ms((snap.get("latency") or {}).get(k)) for k in LATENCY_KEYS},
        "stages_p50_ms": {k: v["p50"] for k, v in stages.items()},
        "slowest_stage": slowest,
        "fps": {k: fps.get(k) for k in ("received", "processed", "client_camera")},
        "frames": {k: frames.get(k) for k in ("received", "processed", "dropped", "drop_rate")},
        "compose": {
            "sentences": comp.get("sentences"), "llm_sentences": comp.get("llm_sentences"),
            "first_pass_rate": comp.get("first_pass_rate"), "retries_per_sentence": comp.get("retries_per_sentence"),
            "fallback_rate": comp.get("fallback_rate"), "fallback_streak": comp.get("fallback_streak"),
            "errors": comp.get("errors"),
        },
        "tokens_today": {k: today.get(k) for k in ("input", "output", "calls")},
        "alerts_active": [f"{a.get('rule')} ({a.get('severity')})" for a in _active(snap)],
    }


async def fetch_monitor(base_url: str, minutes: int | None = None) -> dict[str, Any]:
    window = _window_s(minutes)
    r = await _http_get(f"{base_url.rstrip('/')}/api/monitor", params={"window": window} if window else None)
    r.raise_for_status()
    return r.json()


async def get_metrics(base_url: str, minutes: int | None = None) -> dict[str, Any]:
    try:
        return metrics_summary(await fetch_monitor(base_url, minutes))
    except httpx.HTTPError as exc:
        return {"service": SERVICE, "reachable": False, "error": type(exc).__name__}


# ---------------------------------------------------------------------------
# Tool 3: get_recent_logs — logs/alerts.jsonl (bật/tắt cảnh báo), cùng hình dạng output với bên ObservantAI
# ---------------------------------------------------------------------------
def _parse_ts(entry: dict[str, Any]) -> datetime | None:
    try:
        ts = datetime.fromisoformat(str(entry.get("ts", "")))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def level_of(entry: dict[str, Any]) -> str:
    return LEVEL_OF.get((entry.get("state"), entry.get("severity")), "info")    # resolved -> info


def compact_alert(entry: dict[str, Any]) -> str:
    """{"ts":..., "rule":..., "state":"firing", ...} -> '04:38:40 warning firing mediapipe_slow value=92.5 ...'"""
    parts = [str(entry.get("ts", ""))[11:19], level_of(entry), str(entry.get("state", "?")), str(entry.get("rule", "?"))]
    value = entry.get("value")
    if isinstance(value, (int, float)):
        parts.append(f"value={round(value, 2)}")
    if entry.get("threshold") is not None:
        parts.append(f"threshold={entry['threshold']}")
    if entry.get("duration_s") is not None:
        parts.append(f"duration_s={entry['duration_s']}")
    if entry.get("detail"):
        parts.append(f"detail={entry['detail']}")
    return " ".join(parts)


def read_alert_log(path: str | Path, minutes: int | None, now: datetime) -> list[dict[str, Any]] | None:
    """200 dòng cuối của alerts.jsonl (bỏ dòng hỏng), lọc N phút gần nhất nếu có. Không có file -> None."""
    p = Path(path)
    if not p.exists():
        return None
    with p.open(encoding="utf-8") as f:
        tail = deque(f, maxlen=LOG_WINDOW)
    entries = []
    for line in tail:
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict):
            entries.append(e)
    if minutes is not None:
        since = now - timedelta(minutes=max(1, min(int(minutes), 60)))
        entries = [e for e in entries if (ts := _parse_ts(e)) and ts >= since]
    return entries


def alert_log_summary(entries: list[dict[str, Any]], *, lines: int = 10, level: str | None = None,
                      minutes: int | None = None, now: datetime) -> dict[str, Any]:
    lines = max(1, min(int(lines), MAX_LOG_LINES))
    firing = [e for e in entries if e.get("state") == "firing"]
    # Cảnh báo còn đang bật theo nhật ký: lần ghi cuối của quy tắc là firing
    last_state: dict[str, str] = {}
    for e in entries:
        last_state[str(e.get("rule"))] = str(e.get("state"))
    matched = [e for e in entries if level is None or level_of(e) == level]
    selected = matched[-lines:]
    return {
        "service": SERVICE,
        "available": True,
        "now_utc": now.strftime("%H:%M:%S"),
        "window": f"{minutes} phút gần nhất" if minutes else f"{LOG_WINDOW} dòng cuối của nhật ký cảnh báo",
        "note": "Nhật ký cảnh báo của ViSign (không có log từng request). error = critical đang bật, "
                "warning = warning đang bật, info = đã tắt.",
        "summary": {
            "fired": len(firing),
            "resolved": sum(1 for e in entries if e.get("state") == "resolved"),
            "fired_by_rule": dict(Counter(str(e.get("rule")) for e in firing).most_common(5)),
            "still_firing": sorted(r for r, st in last_state.items() if st == "firing"),
            "level_counts": dict(Counter(level_of(e) for e in entries)),
        },
        "filter_level": level,
        "returned": len(selected),
        "lines": [compact_alert(e) for e in selected],
    }


async def get_recent_logs(log_path: str | Path, *, lines: int = 10, level: str | None = None,
                    minutes: int | None = None) -> dict[str, Any]:
    now = datetime.now(UTC)
    entries = read_alert_log(log_path, minutes, now)
    if entries is None:
        return {"service": SERVICE, "available": False, "error": "Không tìm thấy file log", "path": str(log_path)}
    return alert_log_summary(entries, lines=lines, level=level, minutes=minutes, now=now)


# ---------------------------------------------------------------------------
# Tool 4: get_overview — ok / warn / crit + gợi ý khâu gốc do CODE rút ra
# ---------------------------------------------------------------------------
def stage_origin_hint(snap: dict[str, Any]) -> str | None:
    """Kết luận cố định từ cảnh báo đang bật + số liệu từng khâu, để model nhỏ không tự đoán sai nguyên nhân."""
    active = {str(a.get("rule")) for a in _active(snap)}
    if not active:
        return None
    th = _thresholds(snap)
    stages = snap.get("stages") or {}
    lat = snap.get("latency") or {}
    comp = snap.get("compose") or {}
    mp50 = float((stages.get("mediapipe") or {}).get("p50") or 0)
    mp_slow = mp50 > float(th.get("mediapipe_slow") or 60)
    frame_p95 = float((lat.get("frame_e2e_ms") or {}).get("p95") or 0)
    errs = comp.get("errors") or {}
    llm_errors = sum(int(errs.get(k) or 0) for k in ("format", "semantic", "call"))
    hints: list[str] = []

    if "e2e_frame_latency" in active:
        if mp_slow:
            hints.append(f"Độ trễ frame cao do khâu MediaPipe chậm (p50 {mp50:.0f} ms): máy chậm, không phải mạng "
                         "hay LLM.")
        else:
            pipe = {k: float((stages.get(k) or {}).get("p50") or 0) for k in PIPELINE_STAGES if k in stages}
            worst = max(pipe, key=lambda k: pipe[k]) if pipe else "?"
            hints.append(f"Độ trễ frame cao, khâu chậm nhất là {worst} (p50 {pipe.get(worst, 0):.0f} ms).")
    elif "mediapipe_slow" in active:
        hints.append(f"MediaPipe chậm (p50 {mp50:.0f} ms) nhưng độ trễ frame đầu-cuối vẫn trong ngưỡng: dấu hiệu sớm, "
                     "chưa phải sự cố.")
    if "e2e_client_latency" in active and "e2e_frame_latency" not in active:
        hints.append(f"Trình duyệt đo chậm nhưng backend xử lý frame nhanh (p95 {frame_p95:.0f} ms): nghẽn ở mạng "
                     "hoặc trình duyệt, không phải pipeline.")
    if "frame_drop_rate" in active:
        if mp_slow or "e2e_frame_latency" in active:
            hints.append("Bỏ frame vì pipeline xử lý không kịp (MediaPipe hoặc khâu khác chậm).")
        else:
            hints.append("Bỏ frame nhưng các khâu không chậm: camera gửi nhanh hơn mức xử lý, nên giảm max_fps.")
    if "fallback_streak" in active or "validation_error_repeat" in active:
        top = Counter(comp.get("error_types") or {}).most_common(1)
        kind = f" (hay gặp: {top[0][0]})" if top else ""
        hints.append(f"LLM trả sai định dạng hoặc ngữ nghĩa nhiều lần liên tiếp{kind}: lỗi ở LLM/prompt, không phải "
                     "nhận dạng ký hiệu.")
    elif "retry_rate" in active:
        hints.append("LLM phải thử lại nhiều khi ghép câu: chất lượng đầu ra LLM giảm, nhận dạng không liên quan.")
    if "e2e_sentence_latency" in active:
        llm_p95 = float((lat.get("llm_attempt_ms") or {}).get("p95") or 0)
        if llm_errors:
            hints.append("Ghép câu chậm vì LLM lỗi và phải thử lại.")
        else:
            hints.append(f"Ghép câu chậm mà LLM không lỗi: LLM phản hồi chậm (mỗi lần gọi p95 {llm_p95:.0f} ms).")
    if "gloss_repeat" in active:
        hints.append("Mô hình nhận dạng lặp lại một gloss: mô hình nhận dạng bị kẹt, không phải LLM.")
    if "daily_tokens" in active:
        hints.append("Vượt ngân sách token trong ngày: chuyện chi phí, không phải sự cố.")
    return " ".join(hints) or None


def overview_summary(snap: dict[str, Any] | None, health: dict[str, Any], *, minutes: int | None = None,
                     now: datetime | None = None) -> dict[str, Any]:
    now = now or datetime.now(UTC)
    if not health.get("reachable") or snap is None:
        status, entry = "crit", {"reachable": False}
    else:
        active = _active(snap)
        sev = {str(a.get("severity")) for a in active}
        incidents = [a for a in active if a.get("rule") != "daily_tokens"]
        status = ("crit" if "critical" in sev or health.get("status") == "degraded"
                  else "warn" if incidents else "ok")
        lat = snap.get("latency") or {}
        entry = {
            "reachable": True,
            **({"health": health["status"]} if "status" in health else {}),
            "session_active": bool(snap.get("session_active")),
            "frame_e2e_p95_ms": _ms(lat.get("frame_e2e_ms"))["p95"],
            "drop_rate": (snap.get("frames") or {}).get("drop_rate"),
            "alerts_active": [f"{a.get('rule')} ({a.get('severity')})" for a in active],
        }
    return {
        "window": f"{minutes} phút gần nhất" if minutes else "cửa sổ mặc định của dashboard",
        "now_utc": now.strftime("%H:%M:%S"),
        "services": {SERVICE: {"status": status, **entry}},
        "error_origin_hint": "visign không kết nối được." if status == "crit" and not entry["reachable"] else None,
        # Thay cho slow_origin_hint của bản web: gợi ý theo KHÂU (MediaPipe, mạng, LLM, mô hình), do code rút ra
        "stage_origin_hint": stage_origin_hint(snap) if snap is not None else None,
    }


async def get_overview(base_url: str, minutes: int | None = None) -> dict[str, Any]:
    health = await check_health(base_url)
    snap = None
    if health.get("reachable"):
        try:
            snap = await fetch_monitor(base_url, minutes)
        except httpx.HTTPError:
            snap = None
    return overview_summary(snap, health, minutes=minutes)
