"""Ước tính số lần gọi, token và chi phí của thí nghiệm A, B, C trước khi chạy LLM thật. Không gọi LLM.

    python -m experiments.estimate                         # in bảng
    python -m experiments.estimate --write                 # ghi thêm docs/gd7/uoc_tinh_chi_phi.md
    python -m experiments.estimate --measured <..._ledger.jsonl>     # thay giả định bằng token đo được ở lần chạy thử

Giá lấy từ LLM_PRICE_* trong .env (nếu đặt), ngược lại từ bảng [pricing.models] của backend/resources/monitoring.toml.

Token đầu vào và phần nhìn thấy của đầu ra đã ĐO bằng bộ mã hóa o200k_base trên đúng prompt và bộ câu của dự án (2026-12-12).
Token suy luận ẩn của model CHƯA đo được khi chưa gọi thật: đây là phần bất định lớn nhất, nên bảng có ba cột.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any

from backend.config import ROOT, Settings, get_settings

TOKENS_IN = 321             # prompt v1 287 + chuỗi gloss 24 + khung tin nhắn ~10
TOKENS_IN_RETRY = 110       # thêm khi gửi kèm đầu ra sai (~50) và thông báo lỗi (~60, chưa đo)
TOKENS_VISIBLE = 50         # JSON trả lời
REASONING = {"thấp": 100, "dự kiến": 300}       # GIẢ ĐỊNH, chưa đo
CAP_DEFAULT = 2000          # LLM_MAX_TOKENS đề nghị cho model có suy luận
FIRST_FAIL = 0.10           # GIẢ ĐỊNH: tỷ lệ lần đầu sai, chỉ dùng để ước số lần gọi
DOC = ROOT / "docs" / "gd7" / "uoc_tinh_chi_phi.md"


def retry_calls(p: float = FIRST_FAIL, max_retries: int = 3) -> float:
    """Số lần gọi trung bình mỗi câu khi mỗi lần thử sai với xác suất p."""
    return sum(p**k for k in range(max_retries + 1))


def model_price(settings: Settings) -> tuple[Any, str]:
    """Giá của OPENAI_MODEL, kể cả khi đang MOCK_LLM=true."""
    from backend.observability.config import load_monitoring_config, resolve_price

    return resolve_price(load_monitoring_config(settings.monitoring_config_path).pricing, str(settings.openai_model),
                         settings.llm_price_input_per_1m, settings.llm_price_output_per_1m)


def cost(settings: Settings, plan: dict[str, Any], measured: dict[str, float] | None = None) -> dict[str, dict[str, float]]:
    """plan: calls_min, calls_expected, calls_max. -> {cột: {calls, tokens_in, tokens_out, usd}}."""
    price, _ = model_price(settings)
    cap = settings.llm_max_tokens if settings.llm_max_tokens >= 1000 else CAP_DEFAULT
    tin, tout = (measured["in"], measured["out"]) if measured else (TOKENS_IN + TOKENS_IN_RETRY * FIRST_FAIL, None)
    cols = {name: (plan["calls_expected"], tin, TOKENS_VISIBLE + r) for name, r in REASONING.items()}
    if tout is not None:
        cols = {"theo số đo": (plan["calls_expected"], tin, tout)}
    cols["xấu nhất"] = (plan["calls_max"], TOKENS_IN + TOKENS_IN_RETRY, cap)
    out = {}
    for name, (calls, i, o) in cols.items():
        out[name] = {"calls": round(calls), "tokens_in": round(calls * i), "tokens_out": round(calls * o),
                     "usd": (calls * i * price.input_per_1m + calls * o * price.output_per_1m) / 1e6}
    return out


def plans(settings: Settings) -> dict[str, dict[str, Any]]:
    """Kế hoạch mặc định của ba thí nghiệm khi chạy LLM thật."""
    from experiments import exp_a_retry as A
    from experiments import exp_b_tool_validation as B
    from experiments import exp_c_canary as C
    from experiments.gloss_sequences import load
    from tools.canary_drills import SCENARIOS

    rows = load()["sequences"]
    return {"A": A.plan([r for r in rows if r["n"] >= 2], 1), "B": B.plan(rows, B.REPEATS),
            "C": C.plan([s.key for s in SCENARIOS], 3, C.REAL, True)}


def measured_tokens(paths: list[Path]) -> dict[str, float]:
    from experiments.common import read_jsonl

    ok = [r for p in paths for r in read_jsonl(p) if r["error"] is None]
    if not ok:
        raise SystemExit("ledger không có lần gọi thành công nào")
    return {"n": len(ok), "in": sum(r["tokens_in"] for r in ok) / len(ok), "out": sum(r["tokens_out"] for r in ok) / len(ok),
            "reasoning": sum(r["reasoning"] for r in ok) / len(ok), "ms": sum(r["ms"] for r in ok) / len(ok)}


def suggested_budget(est: dict[str, dict[str, float]]) -> int:
    """1,5 lần cột dự kiến, làm tròn lên USD."""
    return math.ceil(1.5 * (est.get("theo số đo") or est["dự kiến"])["usd"])


def markdown(settings: Settings, measured: dict[str, float] | None = None) -> str:
    price, src = model_price(settings)
    ps = plans(settings)
    est = {k: cost(settings, p, measured) for k, p in ps.items()}
    cols = list(next(iter(est.values())))
    md = ["# Ước tính token và chi phí GĐ7", "",
          f"Sinh bởi `python -m experiments.estimate --write` ({time.strftime('%Y-%m-%d')}). Chưa gọi LLM lần nào.", "",
          f"- Model `{settings.openai_model}`, giá {price.input_per_1m:g} USD đầu vào và {price.output_per_1m:g} USD đầu ra mỗi 1 triệu token "
          + {"env": "(LLM_PRICE_* trong .env).", "table": "(bảng giá trong `monitoring.toml`: giá niêm yết của OpenAI; endpoint trung gian có thể tính khác).",
             "unknown": "**(CHƯA CÓ GIÁ trong `monitoring.toml`)**."}[src]]
    if measured:
        md.append(f"- Token mỗi lần gọi **đo được** trên {measured['n']} lần gọi thật: vào {measured['in']:.0f}, ra {measured['out']:.0f} "
                  f"(trong đó suy luận {measured['reasoning']:.0f}), {measured['ms'] / 1000:.1f} s mỗi lần.")
    else:
        md += [f"- Đã đo bằng bộ mã hóa `o200k_base`: đầu vào khoảng {TOKENS_IN} token mỗi lần gọi, câu trả lời khoảng {TOKENS_VISIBLE} token.",
               f"- **Giả định, chưa đo:** token suy luận ẩn {REASONING['thấp']} (cột thấp) hoặc {REASONING['dự kiến']} (cột dự kiến) mỗi lần gọi; "
               f"{FIRST_FAIL:.0%} lần đầu sai."]
    cap = settings.llm_max_tokens if settings.llm_max_tokens >= 1000 else CAP_DEFAULT
    md += [f"- Cột xấu nhất: số lần gọi tối đa, và mọi câu trả lời đều dùng hết `LLM_MAX_TOKENS` = {cap}. Gần như không thể xảy ra.", "",
           "| thí nghiệm | " + " | ".join(f"{c}: lần gọi | token vào / ra | USD" for c in cols) + " | ngân sách đề nghị |",
           "|---" * (3 * len(cols) + 2) + "|"]
    total = {c: 0.0 for c in cols}
    budget = 0
    for k, e in est.items():
        cells = []
        for c in cols:
            v = e[c]
            total[c] += v["usd"]
            cells.append(f"{v['calls']} | {v['tokens_in'] / 1000:.0f}k / {v['tokens_out'] / 1000:.0f}k | {v['usd']:.2f}")
        budget += suggested_budget(e)
        md.append(f"| {k} | " + " | ".join(cells) + f" | {suggested_budget(e)} USD |")
    md += ["| **cộng** | " + " | ".join(f" |  | **{total[c]:.2f}**" for c in cols) + f" | **{budget} USD** |", "",
           "Ngân sách đề nghị = 1,5 lần cột " + ("theo số đo" if measured else "dự kiến") + ", truyền bằng `--budget-usd`. Script dừng **trước** "
           "lần gọi có thể làm vượt ngân sách; chạy lại cùng lệnh với số lớn hơn thì chạy tiếp từ chỗ dừng.", "",
           f"Thời gian của C: dự kiến khoảng {ps['C']['minutes_expected_est']} phút, tối đa {ps['C']['minutes_upper_est']} phút.", ""]
    return "\n".join(md)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measured", type=Path, nargs="+", default=None, help="file _ledger.jsonl của lần chạy thử")
    ap.add_argument("--write", action="store_true", help=f"ghi {DOC.relative_to(ROOT).as_posix()}")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    md = markdown(get_settings(), measured_tokens(args.measured) if args.measured else None)
    print(md)
    if args.write:
        DOC.write_text(md, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
