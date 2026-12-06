"""MockBackend: LLM giả cho MOCK_LLM=true. Không gọi mạng, không tốn token.

Đọc chuỗi gloss từ tin nhắn user đầu tiên ("g:0.95|g:0.90"), trả JSON SignTranslation hợp lệ
(câu ghép theo luật). Có thể bơm lỗi theo kịch bản để kiểm thử retry/fallback và chạy thí nghiệm A
mà không tốn token: faults = ["bad_json", "ok"] -> lần gọi 1 lỗi, lần 2 đúng, lần 3 lỗi...
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from backend.config import Settings
from backend.llm.client import LLMError, LLMResult, Message, estimate_tokens

FAULTS = ("ok", "bad_json", "wrong_gloss", "missing_field", "extra_field", "reinterpret", "bad_confidence", "api_error")


@dataclass
class MockBackend:
    faults: list[str] = field(default_factory=list)
    uncertain_below: float = 0.6
    latency_ms: float = 0.0
    name: str = "mock"
    calls: int = field(default=0, init=False)
    requests: list[list[Message]] = field(default_factory=list, init=False)   # lưu để test kiểm tra

    def __post_init__(self) -> None:
        unknown = [f for f in self.faults if f not in FAULTS]
        if unknown:
            raise ValueError(f"LLM_MOCK_FAULTS không hợp lệ: {unknown}. Chọn trong {FAULTS}")

    @classmethod
    def from_settings(cls, s: Settings) -> "MockBackend":
        faults = [f.strip() for f in s.llm_mock_faults.split(",") if f.strip()]
        return cls(faults=faults, uncertain_below=s.compose_uncertain_below)

    def complete(self, messages: list[Message], *, max_tokens: int, temperature: float, json_mode: bool) -> LLMResult:
        from backend.compose.prompt import parse_input, rule_sentence

        self.requests.append([dict(m) for m in messages])
        fault = self.faults[self.calls % len(self.faults)] if self.faults else "ok"
        self.calls += 1
        if self.latency_ms:
            time.sleep(self.latency_ms / 1000)
        if fault == "api_error":
            raise LLMError("http", "mock: lỗi máy chủ giả lập", 500)

        user = next(m["content"] for m in messages if m["role"] == "user")
        items = parse_input(user)
        glosses = [g for g, _ in items]
        out: dict[str, object] = {
            "glosses": glosses,
            "sentence_vi": rule_sentence(glosses),
            "confidence": round(sum(c for _, c in items) / len(items), 2),
            "uncertain_glosses": [g for g, c in items if c < self.uncertain_below],
        }
        if fault == "wrong_gloss":
            out["glosses"] = ["cảm ơn", *glosses[1:]]
        elif fault == "missing_field":
            out.pop("uncertain_glosses")
        elif fault == "extra_field":
            out["note"] = "câu đã được ghép"
        elif fault == "reinterpret":
            out["sentence_vi"] = "Cảm ơn " + " ".join(glosses[1:]) + "."
        elif fault == "bad_confidence":
            out["confidence"] = "cao"
        text = json.dumps(out, ensure_ascii=False)
        if fault == "bad_json":
            text = "Đây là kết quả: " + text[:-1]       # có chữ thừa và thiếu dấu đóng
        prompt = "".join(m["content"] for m in messages)
        return LLMResult(text=text, input_tokens=estimate_tokens(prompt), output_tokens=estimate_tokens(text),
                         latency_ms=self.latency_ms, model="mock", backend=self.name, tokens_estimated=True)
