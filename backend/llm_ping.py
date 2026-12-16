"""Kiểm tra kết nối tối thiểu tới endpoint LLM (chuẩn OpenAI).

    python -m backend.llm_ping
    python -m backend.llm_ping --max-tokens-param max_completion_tokens   # nếu model mới báo lỗi max_tokens
    python -m backend.llm_ping --with-extra-headers                        # thử kèm LLM_EXTRA_HEADERS

Chỉ dùng OPENAI_BASE_URL, OPENAI_API_KEY, OPENAI_MODEL (bỏ qua MOCK_LLM). Gửi đúng 1 yêu cầu ngắn,
max_tokens nhỏ, không retry. In ra: thành công/thất bại, mã HTTP, thông báo lỗi (đã lọc khóa), số token.
KHÔNG BAO GIỜ in khóa API hay giá trị header.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Any
from urllib.parse import urlparse

from backend.config import Settings, get_settings, redact

PING_PROMPT = "Trả lời đúng một từ: pong"


def ping(settings: Settings, max_tokens: int = 8, max_tokens_param: str = "max_tokens",
         with_extra_headers: bool = False, http_client: Any = None) -> dict[str, Any]:
    """Gửi 1 yêu cầu, trả dict kết quả (không chứa bí mật)."""
    import openai

    missing = [n for n, v in (("OPENAI_BASE_URL", settings.openai_base_url), ("OPENAI_API_KEY", settings.openai_api_key),
                              ("OPENAI_MODEL", settings.openai_model)) if not v]
    if missing:
        return {"ok": False, "status": None, "error": f"Thiếu biến trong .env: {', '.join(missing)}"}
    assert settings.openai_api_key is not None
    headers = ({k: v.get_secret_value() for k, v in settings.llm_extra_headers.items()}
               if with_extra_headers else None)
    client = openai.OpenAI(api_key=settings.openai_api_key.get_secret_value(), base_url=settings.openai_base_url,
                           default_headers=headers or None, timeout=settings.llm_timeout_s, max_retries=0,
                           http_client=http_client)
    secrets = settings.secrets
    t0 = time.perf_counter()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=settings.openai_model, messages=[{"role": "user", "content": PING_PROMPT}],
            **{max_tokens_param: max_tokens})           # không gửi temperature: model có suy luận từ chối tham số này
    except openai.APIStatusError as e:
        body = getattr(e, "body", None)
        msg = body.get("error", body) if isinstance(body, dict) else None
        msg = msg.get("message") if isinstance(msg, dict) else (msg or e.message)
        return {"ok": False, "status": e.status_code, "error": redact(str(msg)[:400], secrets),
                "latency_ms": (time.perf_counter() - t0) * 1000}
    except openai.APITimeoutError:
        return {"ok": False, "status": None, "error": f"Hết thời gian chờ ({settings.llm_timeout_s:g} s)"}
    except openai.APIConnectionError as e:
        cause = e.__cause__ or e
        return {"ok": False, "status": None,
                "error": redact(f"Không kết nối được: {type(cause).__name__}: {cause}"[:400], secrets)}
    latency = (time.perf_counter() - t0) * 1000
    try:
        resp = raw.parse()
    except Exception as e:  # noqa: BLE001 - endpoint trả 2xx nhưng body không đúng chuẩn OpenAI
        return {"ok": False, "status": raw.http_response.status_code,
                "error": redact(f"Phản hồi không đúng định dạng OpenAI: {type(e).__name__}: {e}"[:400], secrets)}
    usage = resp.usage
    reply = (resp.choices[0].message.content or "") if resp.choices else ""
    return {"ok": True, "status": raw.http_response.status_code, "latency_ms": latency, "model": resp.model,
            "reply": redact(reply[:80], secrets),
            "prompt_tokens": usage.prompt_tokens if usage else None,
            "completion_tokens": usage.completion_tokens if usage else None,
            "total_tokens": usage.total_tokens if usage else None,
            "reasoning_tokens": getattr(getattr(usage, "completion_tokens_details", None), "reasoning_tokens", None),
            "finish_reason": resp.choices[0].finish_reason if resp.choices else None}


def report(result: dict[str, Any], settings: Settings, extra_headers: bool) -> str:
    host = urlparse(settings.openai_base_url or "").netloc or "(chưa đặt)"
    lines = [f"Endpoint: {host} | model: {settings.openai_model or '(chưa đặt)'} | khóa: "
             f"{'đã đặt' if settings.openai_api_key else 'CHƯA đặt'} | header phụ: "
             f"{', '.join(settings.llm_extra_headers) if extra_headers and settings.llm_extra_headers else 'không'}"]
    if result["ok"]:
        lines += [f"THÀNH CÔNG — HTTP {result['status']}, {result['latency_ms']:.0f} ms, model trả về: {result['model']}",
                  f"Trả lời: {result['reply']!r}",
                  f"Token: vào {result['prompt_tokens']}, ra {result['completion_tokens']}, tổng {result['total_tokens']}"
                  + ("" if result["total_tokens"] is not None else " (endpoint không trả usage)")
                  + (f", trong đó {result['reasoning_tokens']} token suy luận" if result.get("reasoning_tokens") else "")]
        if result.get("finish_reason") == "length":
            lines.append("Câu trả lời bị cắt vì --max-tokens quá nhỏ (model có suy luận cần nhiều hơn): thử --max-tokens 500")
    else:
        lines += [f"THẤT BẠI — HTTP {result['status'] if result['status'] is not None else '-'}",
                  f"Lỗi: {result['error']}"]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-tokens", type=int, default=8)
    ap.add_argument("--max-tokens-param", choices=["max_tokens", "max_completion_tokens"], default="max_tokens")
    ap.add_argument("--with-extra-headers", action="store_true", help="gửi kèm LLM_EXTRA_HEADERS (mặc định: không)")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    try:
        settings = get_settings()
    except Exception as e:  # noqa: BLE001 - lỗi cấu hình: pydantic đã ẩn giá trị (hide_input_in_errors)
        print(f"Cấu hình .env không hợp lệ:\n{e}")
        return 2
    result = ping(settings, args.max_tokens, args.max_tokens_param, args.with_extra_headers)
    print(report(result, settings, args.with_extra_headers))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
