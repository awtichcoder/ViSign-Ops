"""Dùng chung cho các script thí nghiệm GĐ7.

Quy tắc: số liệu thí nghiệm phải đến từ LLM thật. Khi MOCK_LLM=true, script TỪ CHỐI chạy, trừ khi có cờ
--allow-mock (chỉ để thử pipeline). Khi đó kết quả được đánh dấu rõ: llm_backend="mock", tên file có
hậu tố _MOCK và có dòng cảnh báo trong báo cáo.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.compose.prompt import PROMPT_VERSION
from backend.config import ROOT, Settings

RESULTS_DIR = ROOT / "experiments" / "results"
MAX_TRUNCATED = 5
REAL_RPM = 60.0
CHARS_PER_TOKEN_MIN = 1.4           # chuỗi gloss tốn token nhất (đo bằng o200k_base: 1,49 ký tự/token): dùng để giữ chỗ ngân sách
MOCK_WARNING = ("CẢNH BÁO: chạy với MOCK_LLM=true (--allow-mock). Số liệu KHÔNG phải của LLM thật, "
                "chỉ để kiểm thử pipeline, không dùng để kết luận.")


class MockNotAllowed(SystemExit):
    pass


class StopExperiment(RuntimeError):
    """Dừng giữa chừng để không tốn token vô ích (hết hạn mức gọi, endpoint lỗi liên tục). Phần đã xong được giữ."""


TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
BACKOFF_S = (5.0, 20.0, 60.0, 180.0)        # lỗi tạm thời (quá tải, mạng): chờ rồi gọi lại, hết lượt thì dừng để chạy tiếp sau


def _transient(e: Any) -> bool:
    return e.kind in ("timeout", "connection") or (e.status in TRANSIENT_STATUS)


class GuardedClient:
    """Bọc LLMClient cho thí nghiệm: ngân sách, hạn mức số lần gọi, giới hạn tốc độ, sổ chi tiêu, dừng khi endpoint hỏng.

    - budget_usd: tính trên TOÀN BỘ lần chạy, kể cả các đoạn trước khi bị dừng (đọc lại từ sổ `ledger`). Trước mỗi lần gọi,
      giữ chỗ chi phí xấu nhất (đầu vào + trọn llm_max_tokens đầu ra), nên tổng chi không vượt ngân sách kể cả khi gọi song song.
    - rpm: các lần gọi cách nhau ít nhất 60/rpm giây. Thời gian chờ cộng vào `waited_s` để trừ khỏi độ trễ đo được.
    - ledger: mỗi lần gọi một dòng JSON (token, chi phí, thời gian, lỗi), KHÔNG có nội dung.
    - wait_and_retry=True (A, B, cổng phát hành): lỗi tạm thời thì chờ rồi gọi lại; lỗi khác (khóa sai, tham số sai) thì dừng ngay.
      wait_and_retry=False (C, lưu lượng live): không chờ, lỗi đi vào đường fallback như khi chạy thật; quá `max_errors` lỗi
      liên tiếp thì dừng.
    - Khi dừng: raise_on_stop=True thì ném StopExperiment; False (trong máy chủ live) thì chỉ đặt `stopped` và ném LLMError, công cụ
      hủy vòng đang chạy.
    """

    def __init__(self, inner: Any, max_calls: int, max_errors: int = 5, raise_on_stop: bool = True,
                 budget_usd: float | None = None, ledger: Path | None = None, rpm: float | None = None,
                 backoff: tuple[float, ...] = BACKOFF_S, sleep: Any = time.sleep, clock: Any = time.monotonic) -> None:
        self.inner, self.max_calls, self.max_errors, self.raise_on_stop = inner, max_calls, max_errors, raise_on_stop
        self.budget_usd, self.ledger, self.rpm, self.backoff = budget_usd, ledger, rpm, backoff
        self._sleep, self._clock = sleep, clock
        self.wait_and_retry = raise_on_stop
        self.calls = 0                                          # của đoạn chạy này
        self.spent_before = sum(r["cost"] for r in read_jsonl(ledger)) if ledger is not None and ledger.exists() else 0.0
        self.spent = 0.0
        self.waited_s = 0.0
        self.transient_errors = 0
        self._reserved = 0.0
        self._next_slot = 0.0
        self._errors = 0
        self._truncated = 0
        self.stopped: str | None = None
        self._lock = threading.Lock()

    def __getattr__(self, name: str) -> Any:            # backend, backend_kind, model, price, settings
        return getattr(self.inner, name)

    @property
    def spent_total(self) -> float:
        return self.spent_before + self.spent

    def _stop(self, reason: str) -> None:
        self.stopped = reason
        if self.raise_on_stop:
            raise StopExperiment(reason)

    def _refuse(self) -> None:
        from backend.llm.client import LLMError

        raise StopExperiment(self.stopped or "") if self.raise_on_stop else LLMError("budget", str(self.stopped))

    def _worst_cost(self, messages: list[dict[str, str]], max_tokens: int | None) -> float:
        price, _ = self.inner.price
        tokens_in = sum(len(m["content"]) for m in messages) / CHARS_PER_TOKEN_MIN + 20
        return (tokens_in * price.input_per_1m + (max_tokens or self.inner.settings.llm_max_tokens) * price.output_per_1m) / 1e6

    def _admit(self, worst: float) -> float:
        """Kiểm hạn mức, giữ chỗ ngân sách, xếp lượt theo rpm. -> số giây phải chờ."""
        with self._lock:
            if self.stopped is None and self.calls >= self.max_calls:
                self._stop(f"đã dùng hết hạn mức {self.max_calls} lần gọi LLM (--max-calls)")
            if self.stopped is None and self.budget_usd is not None and \
                    self.spent_total + self._reserved + worst > self.budget_usd:
                self._stop(f"ngân sách {self.budget_usd:g} USD không đủ cho lần gọi tiếp theo (đã chi {self.spent_total:.4f} USD). "
                           "Chạy lại cùng lệnh với --budget-usd lớn hơn để tiếp tục")
            if self.stopped is not None:
                self._refuse()
            self.calls += 1
            self._reserved += worst
            if not self.rpm:
                return 0.0
            now = self._clock()
            slot = max(now, self._next_slot)
            self._next_slot = slot + 60.0 / self.rpm
            return float(slot - now)

    def _wait(self, seconds: float) -> None:
        if seconds > 0:
            self._sleep(seconds)
            with self._lock:
                self.waited_s += seconds

    def _record(self, worst: float, res: Any, err: Any, ms: float) -> None:
        with self._lock:
            self._reserved -= worst
            cost = 0.0 if res is None else res.cost_usd
            self.spent += cost
            if self.ledger is not None:
                append_jsonl(self.ledger, {
                    "ts": datetime.now(UTC).isoformat(timespec="seconds"), "cost": cost, "ms": round(ms, 1),
                    "tokens_in": 0 if res is None else res.input_tokens, "tokens_out": 0 if res is None else res.output_tokens,
                    "reasoning": 0 if res is None else res.reasoning_tokens, "truncated": res is not None and res.truncated,
                    "estimated": res is not None and res.tokens_estimated,
                    "error": None if err is None else f"{err.kind}{f' {err.status}' if err.status else ''}"})

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> Any:
        from backend.llm.client import LLMError

        worst = self._worst_cost(messages, kwargs.get("max_tokens"))
        for attempt in range(len(self.backoff) + 1):
            self._wait(self._admit(worst))
            t0 = time.perf_counter()
            try:
                res = self.inner.complete(messages, **kwargs)
            except LLMError as e:
                ms = (time.perf_counter() - t0) * 1000
                self._record(worst, None, e, ms)
                self.transient_errors += _transient(e)
                if not self.wait_and_retry:
                    with self._lock:
                        self._errors += 1
                        if self._errors >= self.max_errors:
                            self._stop(f"{self._errors} lần gọi LLM lỗi liên tiếp ({e})")
                    raise
                if not _transient(e) or attempt == len(self.backoff):
                    self._stop(f"endpoint từ chối: {e}" if not _transient(e) else f"endpoint vẫn lỗi sau {attempt + 1} lần thử ({e})")
                    raise
                self._wait(self.backoff[attempt])
                with self._lock:
                    self.waited_s += ms / 1000              # thời gian của lần gọi hỏng cũng không tính vào độ trễ câu
                continue
            self._record(worst, res, None, (time.perf_counter() - t0) * 1000)
            with self._lock:
                self._errors = 0
                self._truncated = self._truncated + 1 if res.truncated else 0
                if self._truncated >= MAX_TRUNCATED:
                    self._stop(f"{self._truncated} câu trả lời liên tiếp bị cắt ở {self.inner.settings.llm_max_tokens} token: tăng "
                               "LLM_MAX_TOKENS (model có suy luận tính cả token suy luận vào giới hạn này)")
            return res
        raise AssertionError("không tới được đây")


# ---- lần chạy: tự tìm lần chạy dở để chạy tiếp ------------------------------------------------------------------------
class RunFiles:
    """Các file của một lần chạy: <stem>_state.json (cấu hình + đã xong chưa), _raw.jsonl (kết quả từng đơn vị), _ledger.jsonl.

    Chạy lại ĐÚNG lệnh cũ sau khi bị dừng (hết ngân sách, mất mạng, tắt máy) thì tự chạy tiếp lần chạy dở gần nhất có cùng
    cấu hình. `fresh=True`: bỏ lần chạy dở, bắt đầu lần mới."""

    def __init__(self, out: Path, meta: dict[str, Any], config: dict[str, Any], fresh: bool = False) -> None:
        config = json.loads(json.dumps(config, ensure_ascii=False, default=str))
        self.resumed = False
        found = None
        if not fresh:
            for p in sorted(out.glob(f"{meta['experiment']}_*_state.json"), reverse=True):
                st = json.loads(p.read_text(encoding="utf-8"))
                if not st["complete"] and st["config"] == config and st["llm_backend"] == meta["llm_backend"]:
                    found = (p, st)
                    break
        if found:
            self.state_path, self.state = found
            meta["started_at"] = self.state["started_at"]
            self.resumed = True
            print(f"Chạy TIẾP lần chạy dở bắt đầu lúc {meta['started_at']} (muốn chạy mới: --fresh)", flush=True)
        else:
            self.state_path = result_path(out, meta, "x")
            while self.state_path.with_name(self.state_path.stem + "_state.json").exists():     # hai lần chạy trong cùng một giây
                self.state_path = self.state_path.with_name(self.state_path.stem + "b.x")
            self.state_path = self.state_path.with_name(self.state_path.stem + "_state.json")
            self.state = {"experiment": meta["experiment"], "llm_backend": meta["llm_backend"],
                          "started_at": meta["started_at"], "config": config, "complete": False, "segments": []}
        self.stem = self.state_path.name.removesuffix("_state.json")
        self.raw, self.ledger, self.errors = (out / f"{self.stem}_{k}.jsonl" for k in ("raw", "ledger", "errors"))
        self._save()

    def _save(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.state_path)

    def finish(self, complete: bool, stopped: str | None, client: Any = None) -> None:
        """Ghi lại đoạn vừa chạy. complete=False thì lần sau cùng lệnh sẽ chạy tiếp."""
        seg: dict[str, Any] = {"ended_at": datetime.now(UTC).isoformat(timespec="seconds"), "stopped": stopped}
        if client is not None:
            seg.update(calls=client.calls, usd=round(client.spent, 6), waited_s=round(client.waited_s, 1),
                       transient_errors=client.transient_errors)
        self.state["segments"].append(seg)
        self.state["complete"] = complete
        self._save()

    def spending(self) -> dict[str, Any]:
        return ledger_summary(read_jsonl(self.ledger) if self.ledger.exists() else [])


def ledger_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ok = [r for r in rows if r["error"] is None]
    return {"calls": len(rows), "failed": len(rows) - len(ok), "usd": round(sum(r["cost"] for r in rows), 6),
            "tokens_in": sum(r["tokens_in"] for r in ok), "tokens_out": sum(r["tokens_out"] for r in ok),
            "reasoning": sum(r["reasoning"] for r in ok), "truncated": sum(r["truncated"] for r in ok),
            "usage_estimated": sum(r.get("estimated", False) for r in ok)}


def rpm_of(settings: Settings, args: argparse.Namespace) -> float:
    return float(args.rpm if args.rpm is not None else 0 if settings.mock_llm else args.real_rpm)


def guard_budget(settings: Settings, budget_usd: float | None, experiment: str) -> None:
    """LLM thật: bắt buộc có --budget-usd và có giá của model, nếu không thì không thể dừng đúng lúc."""
    if settings.mock_llm:
        return
    from experiments.estimate import model_price

    _, src = model_price(settings)
    if src == "unknown":
        raise SystemExit(f"[{experiment}] Chưa có giá của model {settings.openai_model}: thêm vào [pricing.models] trong "
                         "backend/resources/monitoring.toml hoặc đặt LLM_PRICE_* trong .env.")
    if budget_usd is None:
        raise SystemExit(f"[{experiment}] LLM thật cần --budget-usd <số USD tối đa>. Xem ước tính: python -m experiments.estimate")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """Khoảng tin cậy 95% Wilson của tỷ lệ k/n."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (0.0 if k == 0 else c - h, 1.0 if k == n else c + h)


def rate(k: int, n: int) -> dict[str, Any]:
    ci = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": list(ci) if ci else None}


def mcnemar_p(b: int, c: int) -> float:
    """McNemar chính xác (hai phía) cho cặp kết quả trên CÙNG câu: b, c = số câu chỉ một bên đúng."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2**n)


def holm(ps: list[float]) -> list[float]:
    """p đã hiệu chỉnh Holm cho một họ phép so."""
    order = sorted(range(len(ps)), key=ps.__getitem__)
    out, worst = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        worst = max(worst, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = worst
    return out


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def add_common_args(ap: argparse.ArgumentParser, rpm: float = REAL_RPM) -> None:
    ap.add_argument("--allow-mock", action="store_true",
                    help="cho phép chạy khi MOCK_LLM=true (kết quả bị đánh dấu MOCK, không dùng để kết luận)")
    ap.add_argument("--plan", action="store_true", help="chỉ in kế hoạch và ước lượng số lần gọi, token; không gọi LLM")
    ap.add_argument("--budget-usd", type=float, default=None,
                    help="ngân sách của cả lần chạy, tính cả các đoạn trước khi bị dừng. Bắt buộc với LLM thật")
    ap.add_argument("--rpm", type=float, default=None,
                    help=f"tối đa số lần gọi LLM mỗi phút, 0 = không giới hạn (mặc định {rpm:g}; mock: không giới hạn)")
    ap.set_defaults(real_rpm=rpm)
    ap.add_argument("--max-calls", type=int, default=None, help="hạn mức số lần gọi LLM của đoạn chạy này")
    ap.add_argument("--fresh", action="store_true", help="bắt đầu lần chạy mới, không chạy tiếp lần dở gần nhất")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR, help="thư mục ghi kết quả")


def guard_backend(settings: Settings, allow_mock: bool, experiment: str) -> dict[str, Any]:
    """Từ chối chạy khi đang ở chế độ mock mà không có --allow-mock. Trả về nhãn chạy để ghi vào kết quả."""
    if settings.mock_llm and not allow_mock:
        raise MockNotAllowed(
            f"[{experiment}] Từ chối chạy: MOCK_LLM=true nên kết quả sẽ không phải của LLM thật.\n"
            "  - Muốn đo thật: đặt MOCK_LLM=false trong .env (đã chạy python -m backend.llm_ping thành công).\n"
            "  - Chỉ thử pipeline: thêm --allow-mock (kết quả bị đánh dấu MOCK).")
    mock = settings.mock_llm
    return {
        "experiment": experiment,
        "llm_backend": "mock" if mock else "real",
        "model": "mock" if mock else str(settings.openai_model),
        "prompt_version": PROMPT_VERSION,
        "validation_level": settings.validation_level,
        "temperature": settings.llm_temperature,
        "reasoning_effort": settings.llm_reasoning_effort,
        "max_tokens": settings.llm_max_tokens,
        "allow_mock": allow_mock,
        "warning": MOCK_WARNING if mock else None,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "python": platform.python_version(),
    }


def result_path(out_dir: Path, meta: dict[str, Any], ext: str) -> Path:
    stamp = meta["started_at"].replace(":", "").replace("-", "")[:15]
    suffix = "_MOCK" if meta["llm_backend"] == "mock" else ""
    return out_dir / f"{meta['experiment']}_{stamp}{suffix}.{ext}"


def print_plan(settings: Settings, p: dict[str, Any]) -> None:
    """--plan: số lần gọi + chi phí ước tính theo giá của OPENAI_MODEL."""
    from experiments.estimate import cost, model_price

    print(p)
    price, src = model_price(settings)
    print(f"model {settings.openai_model}, giá {price.input_per_1m:g}/{price.output_per_1m:g} USD mỗi 1M token (nguồn: {src})")
    for name, v in cost(settings, p).items():
        print(f"  {name}: {v['calls']} lần gọi, {v['tokens_in']} token vào, {v['tokens_out']} token ra, {v['usd']:.2f} USD")


def write_results(out_dir: Path, meta: dict[str, Any], payload: dict[str, Any], markdown: str, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    jp, mp = out_dir / f"{stem}.json", out_dir / f"{stem}.md"
    jp.write_text(json.dumps({"meta": meta, **payload}, ensure_ascii=False, indent=2), encoding="utf-8")
    head = [f"# {meta['experiment']}", ""]
    if meta["warning"]:
        head += [f"> **{meta['warning']}**", ""]
    head += [f"llm_backend: `{meta['llm_backend']}` · model: `{meta['model']}` · prompt: `{meta['prompt_version']}` · "
             f"xác thực: `{meta['validation_level']}` · bắt đầu: {meta['started_at']}", ""]
    mp.write_text("\n".join(head) + markdown + "\n", encoding="utf-8")
    return jp, mp
