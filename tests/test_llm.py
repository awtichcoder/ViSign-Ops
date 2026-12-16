"""Cấu hình, LLMClient (qua transport giả lập, không gọi mạng), mock, llm_ping. Không đọc .env thật."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest

from backend.config import Settings, redact
from backend.llm.client import LLMClient, LLMError, OpenAIBackend
from backend.llm.mock import MockBackend
from backend.llm_ping import ping, report

SECRET = "sk-test-not-a-real-key-0000"   # khóa GIẢ, cố ý không khớp mẫu quét sk-[A-Za-z0-9]{20,}
HEADER_SECRET = "hdr-secret-value-42"
ENV_VARS = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_MODEL", "MOCK_LLM", "LLM_EXTRA_HEADERS", "LLM_MOCK_FAULTS")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for v in ENV_VARS:
        monkeypatch.delenv(v, raising=False)


def make_settings(**kw: Any) -> Settings:
    base: dict[str, Any] = {"openai_api_key": SECRET, "openai_base_url": "http://llm.test/v1", "openai_model": "m-test",
                            "mock_llm": False}
    return Settings(_env_file=None, **{**base, **kw})  # type: ignore[call-arg]


def completion(content: str, usage: bool = True) -> dict[str, Any]:
    out: dict[str, Any] = {"id": "c1", "object": "chat.completion", "created": 0, "model": "m-test",
                           "choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": content}}]}
    if usage:
        out["usage"] = {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    return out


class Recorder:
    """Transport giả: ghi lại request, trả lời theo hàm handler."""

    def __init__(self, handler: Any) -> None:
        self.requests: list[httpx2.Request] = []
        self.handler = handler

    def __call__(self, req: httpx2.Request) -> httpx2.Response:
        self.requests.append(req)
        return self.handler(req, len(self.requests))

    def client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self))


# ---- cấu hình -----------------------------------------------------------------------------------

def test_settings_defaults_are_safe() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.mock_llm is True                         # thiếu MOCK_LLM -> không gọi API thật
    assert s.llm_extra_headers == {} and s.llm_temperature == 0 and s.llm_max_tokens == 150


def test_extra_headers_from_env_json_are_secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_EXTRA_HEADERS", json.dumps({"X-Actor": HEADER_SECRET}))
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.llm_extra_headers["X-Actor"].get_secret_value() == HEADER_SECRET
    assert HEADER_SECRET not in repr(s) and HEADER_SECRET not in str(s.model_dump())


@pytest.mark.parametrize("bad", ['{"X-A": ' + f'"{HEADER_SECRET}"', '["a"]', '{"X-A": 1}'])
def test_bad_extra_headers_error_hides_value(monkeypatch: pytest.MonkeyPatch, bad: str) -> None:
    monkeypatch.setenv("LLM_EXTRA_HEADERS", bad)
    with pytest.raises(Exception) as ei:
        Settings(_env_file=None)  # type: ignore[call-arg]
    assert "LLM_EXTRA_HEADERS" in str(ei.value) and HEADER_SECRET not in str(ei.value)


def test_actor_and_transport_vars_are_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_ACTOR_AUTHORIZATION", "x")
    monkeypatch.setenv("OPENAI_TRANSPORT", "y")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert not any("actor" in k or "transport" in k for k in s.model_dump())


def test_redact_removes_keys() -> None:
    text = f"Incorrect API key {SECRET}; Authorization: Bearer abc.def-123456; hdr {HEADER_SECRET}"
    out = redact(text, [SECRET, HEADER_SECRET])
    assert SECRET not in out and HEADER_SECRET not in out and "abc.def-123456" not in out
    assert "sk-" not in redact("key sk-abcdefghijklmnop leaked").replace("sk-***", "")


# ---- OpenAIBackend qua transport giả ------------------------------------------------------------

def test_openai_backend_sends_extra_headers_and_params() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(200, json=completion('{"ok":1}')))
    s = make_settings(llm_extra_headers={"X-Actor": HEADER_SECRET})
    client = LLMClient(OpenAIBackend(s, http_client=rec.client()), s)
    res = client.complete([{"role": "user", "content": "hi"}])
    req = rec.requests[0]
    body = json.loads(req.content)
    assert req.headers["x-actor"] == HEADER_SECRET and req.headers["authorization"] == f"Bearer {SECRET}"
    assert body["model"] == "m-test" and body["temperature"] == 0 and body["max_tokens"] == 150
    assert body["response_format"] == {"type": "json_object"}
    assert (res.text, res.input_tokens, res.output_tokens, res.http_status) == ('{"ok":1}', 11, 7, 200)
    assert not res.tokens_estimated


def test_openai_backend_cost_and_max_completion_tokens() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(200, json=completion("x")))
    s = make_settings(llm_max_tokens_param="max_completion_tokens", llm_price_input_per_1m=1.0,
                      llm_price_output_per_1m=2.0)
    res = LLMClient(OpenAIBackend(s, http_client=rec.client()), s).complete([{"role": "user", "content": "hi"}])
    body = json.loads(rec.requests[0].content)
    assert "max_tokens" not in body and body["max_completion_tokens"] == 150
    assert res.cost_usd == pytest.approx((11 * 1.0 + 7 * 2.0) / 1e6)


def test_openai_backend_disables_json_mode_when_unsupported() -> None:
    def handler(req: httpx2.Request, n: int) -> httpx2.Response:
        if "response_format" in json.loads(req.content):
            return httpx2.Response(400, json={"error": {"message": "response_format is not supported"}})
        return httpx2.Response(200, json=completion("{}", usage=False))

    rec = Recorder(handler)
    s = make_settings()
    backend = OpenAIBackend(s, http_client=rec.client())
    client = LLMClient(backend, s)
    res = client.complete([{"role": "user", "content": "hi"}])
    assert len(rec.requests) == 2 and not backend.json_supported and res.tokens_estimated
    client.complete([{"role": "user", "content": "hi"}])
    assert len(rec.requests) == 3       # lần sau gửi thẳng không có response_format


def test_openai_backend_http_error_is_redacted() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(401, json={"error": {"message": f"Invalid key {SECRET}"}}))
    s = make_settings(llm_http_retries=0)
    with pytest.raises(LLMError) as ei:
        LLMClient(OpenAIBackend(s, http_client=rec.client()), s).complete([{"role": "user", "content": "hi"}])
    assert ei.value.status == 401 and ei.value.kind == "http" and SECRET not in str(ei.value)


def test_from_settings_picks_backend() -> None:
    assert LLMClient.from_settings(make_settings(mock_llm=True)).backend.name == "mock"
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        LLMClient.from_settings(Settings(_env_file=None, mock_llm=False))  # type: ignore[call-arg]


def test_mock_faults_validated_and_cycle() -> None:
    with pytest.raises(ValueError):
        MockBackend(faults=["nope"])
    m = MockBackend(faults=["bad_json", "ok"])
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "bạn:0.90|hiểu:0.50"}]
    outs = [m.complete(msgs, max_tokens=150, temperature=0, json_mode=True).text for _ in range(3)]
    assert outs[0].startswith("Đây là") and json.loads(outs[1])["uncertain_glosses"] == ["hiểu"]
    assert outs[2].startswith("Đây là")


def test_openai_backend_adapts_to_reasoning_models() -> None:
    """Model có suy luận: từ chối max_tokens và temperature; token suy luận nằm trong đầu ra; cắt giữa chừng thì báo truncated."""
    def handler(req: httpx2.Request, n: int) -> httpx2.Response:
        body = json.loads(req.content)
        if "max_tokens" in body:
            return httpx2.Response(400, json={"error": {"message": "'max_tokens' is not supported, use 'max_completion_tokens' instead."}})
        if "temperature" in body:
            return httpx2.Response(400, json={"error": {"message": "'temperature' is not supported with this model."}})
        c = completion("")
        c["choices"][0]["finish_reason"] = "length"
        c["usage"]["completion_tokens_details"] = {"reasoning_tokens": 7}
        return httpx2.Response(200, json=c)

    rec = Recorder(handler)
    s = make_settings(llm_reasoning_effort="low")
    client = LLMClient(OpenAIBackend(s, http_client=rec.client()), s)
    res = client.complete([{"role": "user", "content": "hi"}])
    assert len(rec.requests) == 3 and res.truncated and res.reasoning_tokens == 7
    client.complete([{"role": "user", "content": "hi"}])
    body = json.loads(rec.requests[3].content)
    assert len(rec.requests) == 4                           # đã nhớ: lần sau chỉ một yêu cầu
    assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 150 and "temperature" not in body


def test_other_bad_request_is_not_retried() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(400, json={"error": {"message": "context too long"}}))
    s = make_settings()
    with pytest.raises(LLMError):
        LLMClient(OpenAIBackend(s, http_client=rec.client()), s).complete([{"role": "user", "content": "hi"}])
    assert len(rec.requests) == 1


# ---- llm_ping ---------------------------------------------------------------------------------

def test_ping_success_reports_tokens_without_key() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(200, json=completion("pong")))
    s = make_settings()
    r = ping(s, http_client=rec.client())
    body = json.loads(rec.requests[0].content)
    assert r["ok"] and r["status"] == 200 and r["total_tokens"] == 18
    assert body["max_tokens"] == 8 and "response_format" not in body
    assert "x-actor" not in rec.requests[0].headers             # mặc định không gửi header phụ
    text = report(r, s, False)
    assert "THÀNH CÔNG" in text and SECRET not in text


def test_ping_failure_shows_status_and_redacted_message() -> None:
    rec = Recorder(lambda req, n: httpx2.Response(403, json={"error": {"message": f"key {SECRET} denied"}}))
    s = make_settings(llm_extra_headers={"X-Actor": HEADER_SECRET})
    r = ping(s, with_extra_headers=True, http_client=rec.client())
    assert not r["ok"] and r["status"] == 403 and len(rec.requests) == 1      # không retry
    assert rec.requests[0].headers["x-actor"] == HEADER_SECRET
    text = report(r, s, True)
    assert "THẤT BẠI" in text and "403" in text and SECRET not in text and HEADER_SECRET not in text
    assert "X-Actor" in text            # chỉ in TÊN header


def test_ping_missing_config() -> None:
    r = ping(Settings(_env_file=None))  # type: ignore[call-arg]
    assert not r["ok"] and "OPENAI_API_KEY" in r["error"]


def test_env_example_loads_with_safe_defaults() -> None:
    from backend.config import ROOT

    s = Settings(_env_file=ROOT / ".env.example")  # type: ignore[call-arg]
    assert s.mock_llm is True and s.openai_api_key is None and s.llm_extra_headers == {}
    assert s.llm_max_tokens == 150 and s.compose_max_retries == 3 and s.compose_cache_path is None
