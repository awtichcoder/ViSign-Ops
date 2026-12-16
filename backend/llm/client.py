"""LLMClient: lớp bọc gọi LLM, tách khỏi nhà cung cấp.

    client = LLMClient.from_settings()          # MOCK_LLM=true -> MockBackend, ngược lại OpenAIBackend
    res = client.complete([{"role": "system", ...}, {"role": "user", ...}])
    res.text, res.input_tokens, res.output_tokens, res.cost_usd, res.latency_ms

Đổi nhà cung cấp = viết một lớp mới theo giao thức ChatBackend, không sửa code ghép câu.
Mọi thông báo lỗi đi qua redact(): không bao giờ chứa khóa API hay giá trị header phụ.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.config import Settings, get_settings, redact

Message = dict[str, str]


@dataclass(frozen=True)
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str
    backend: str                      # "openai" | "mock"
    tokens_estimated: bool = False    # True khi endpoint không trả usage (ước tính ~4 ký tự/token)
    http_status: int | None = None
    cost_usd: float = 0.0
    reasoning_tokens: int = 0         # phần token suy luận ẩn, đã nằm trong output_tokens
    truncated: bool = False           # đầu ra bị cắt vì chạm llm_max_tokens


class LLMError(Exception):
    """Lỗi gọi LLM (mạng, HTTP, timeout). message đã được redact."""

    def __init__(self, kind: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{kind}{f' {status}' if status else ''}: {message}")
        self.kind, self.status, self.message = kind, status, message


class ChatBackend(Protocol):
    name: str

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, json_mode: bool) -> LLMResult: ...


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4))


@dataclass
class OpenAIBackend:
    """Endpoint tương thích OpenAI qua SDK chính thức, base_url lấy từ cấu hình."""

    settings: Settings
    http_client: Any = None                       # httpx2.Client tùy chọn (test dùng MockTransport)
    name: str = "openai"
    json_supported: bool = field(default=True, init=False)
    temperature_supported: bool = field(default=True, init=False)      # model có suy luận thường từ chối temperature
    max_tokens_param: str = field(default="max_tokens", init=False)

    def __post_init__(self) -> None:
        from openai import OpenAI

        s = self.settings
        s.require_endpoint()
        assert s.openai_api_key is not None
        self._client = OpenAI(
            api_key=s.openai_api_key.get_secret_value(),
            base_url=s.openai_base_url,
            default_headers={k: v.get_secret_value() for k, v in s.llm_extra_headers.items()} or None,
            timeout=s.llm_timeout_s,
            max_retries=s.llm_http_retries,
            http_client=self.http_client,
        )
        self.json_supported = s.llm_json_mode
        self.max_tokens_param = s.llm_max_tokens_param

    def _drop_rejected_param(self, message: str, sent: dict[str, Any]) -> bool:
        """Endpoint từ chối một tham số tùy chọn ĐÃ GỬI: nhớ lại để các lần sau không gửi. -> True nếu nên gọi lại."""
        if "response_format" in sent and "response_format" in message:
            self.json_supported = False
        elif "max_tokens" in sent and "max_completion_tokens" in message:
            self.max_tokens_param = "max_completion_tokens"
        elif "temperature" in sent and "temperature" in message:
            self.temperature_supported = False
        else:
            return False
        return True

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, json_mode: bool) -> LLMResult:
        import openai

        s = self.settings
        t0 = time.perf_counter()
        try:
            while True:
                kwargs: dict[str, Any] = {"model": s.openai_model, "messages": messages, self.max_tokens_param: max_tokens}
                if self.temperature_supported:
                    kwargs["temperature"] = temperature
                if s.llm_reasoning_effort is not None:
                    kwargs["reasoning_effort"] = s.llm_reasoning_effort
                if json_mode and self.json_supported:
                    kwargs["response_format"] = {"type": "json_object"}
                try:
                    raw = self._client.chat.completions.with_raw_response.create(**kwargs)
                    break
                except openai.BadRequestError as e:         # mỗi tham số chỉ bị bỏ một lần, nên vòng lặp luôn dừng
                    if not self._drop_rejected_param(str(e), kwargs):
                        raise
        except openai.APIStatusError as e:
            raise LLMError("http", redact(_status_message(e), s.secrets), e.status_code) from None
        except openai.APITimeoutError:
            raise LLMError("timeout", f"quá {s.llm_timeout_s:g} s") from None
        except openai.APIConnectionError as e:
            raise LLMError("connection", redact(str(e), s.secrets)) from None
        latency = (time.perf_counter() - t0) * 1000
        resp = raw.parse()
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = resp.usage
        detail = getattr(usage, "completion_tokens_details", None)
        prompt_text = "".join(m["content"] for m in messages)
        return LLMResult(
            text=text,
            input_tokens=usage.prompt_tokens if usage else estimate_tokens(prompt_text),
            output_tokens=usage.completion_tokens if usage else estimate_tokens(text),
            latency_ms=latency, model=resp.model or str(s.openai_model), backend=self.name,
            tokens_estimated=usage is None, http_status=raw.http_response.status_code,
            reasoning_tokens=getattr(detail, "reasoning_tokens", None) or 0,
            truncated=bool(resp.choices) and resp.choices[0].finish_reason == "length",
        )


def _status_message(e: Any) -> str:
    body = getattr(e, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
    return str(getattr(e, "message", e))[:300]


class LLMClient:
    def __init__(self, backend: ChatBackend, settings: Settings | None = None) -> None:
        self.backend = backend
        self.settings = settings or get_settings()
        self._price: tuple[Any, str] | None = None

    @classmethod
    def from_settings(cls, settings: Settings | None = None, http_client: Any = None) -> LLMClient:
        s = settings or get_settings()
        if s.mock_llm:
            from backend.llm.mock import MockBackend

            return cls(MockBackend.from_settings(s), s)
        return cls(OpenAIBackend(s, http_client=http_client), s)

    @property
    def backend_kind(self) -> str:
        """"mock" | "real": ghi vào mọi log và trace để không lẫn số liệu giả lập với số liệu thật."""
        return "mock" if self.backend.name == "mock" else "real"

    @property
    def model(self) -> str:
        return "mock" if self.backend.name == "mock" else str(self.settings.openai_model)

    def complete(self, messages: list[Message], *, max_tokens: int | None = None, temperature: float | None = None,
                 json_mode: bool = True) -> LLMResult:
        s = self.settings
        res = self.backend.complete(messages, max_tokens=max_tokens or s.llm_max_tokens,
                                    temperature=s.llm_temperature if temperature is None else temperature,
                                    json_mode=json_mode)
        price, _ = self.price
        cost = (res.input_tokens * price.input_per_1m + res.output_tokens * price.output_per_1m) / 1e6
        return LLMResult(**{**res.__dict__, "cost_usd": cost})

    @property
    def price(self) -> tuple[Any, str]:
        """(giá USD/1M token, nguồn "env" | "table" | "unknown"): LLM_PRICE_* trong .env nếu > 0, ngược lại bảng giá
        theo model trong MONITORING_CONFIG_PATH (GĐ5)."""
        if self._price is None:
            from backend.observability.config import PricingConfig, load_monitoring_config, resolve_price

            s = self.settings
            try:
                table = load_monitoring_config(s.monitoring_config_path).pricing
            except FileNotFoundError:
                table = PricingConfig()
            self._price = resolve_price(table, self.model, s.llm_price_input_per_1m, s.llm_price_output_per_1m)
        return self._price
