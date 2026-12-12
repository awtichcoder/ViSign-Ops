"""System prompt ghép câu (phiên bản v1) và định dạng đầu vào gọn.

- Prompt ngắn, đúng 1 ví dụ. Mọi gloss trong ví dụ phải thuộc từ điển 30 từ (có test kiểm tra).
- Quy tắc không suy diễn: "vui mừng" không được dịch thành "cảm ơn" (docs/gd3_notes.md).
- Input gọn: "chúng tôi:0.95|đi học:0.90".
- Retry chỉ gửi đầu ra lỗi gần nhất và thông báo lỗi ngắn gọn, không gửi lại cả hội thoại.

GĐ6: prompt có phiên bản (`PROMPTS`), mỗi phiên bản release (stable/canary) chọn một phiên bản prompt trong
backend/resources/releases.toml. Phiên bản thử nghiệm (ví dụ bản bỏ ví dụ cho kịch bản canary) đăng ký bằng
`register_prompt` ở công cụ chạy kịch bản, không nằm trong bảng mặc định.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from backend.llm.client import Message

PROMPT_VERSION = "v1"
EXAMPLE_INPUT = "chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55"
EXAMPLE_OUTPUT = ('{"glosses":["chúng tôi","đi học","ba","tháng"],"sentence_vi":"Chúng tôi đi học ba tháng.",'
                  '"confidence":0.8,"uncertain_glosses":["tháng"]}')

SYSTEM_PROMPT_TEMPLATE = """Chuyển chuỗi gloss Ngôn ngữ Ký hiệu Việt Nam (kèm độ tin cậy) thành một câu tiếng Việt tự nhiên.
- Được thêm hư từ (sẽ, đã, đang, thì, là, có, không...) và sắp xếp lại trật tự từ để câu đúng ngữ pháp, nhưng không thêm ý mới.
- Giữ đúng nghĩa từng gloss, không suy diễn sang nghĩa khác (ví dụ "vui mừng" không được dịch thành "cảm ơn"). Câu phải dùng đủ mọi gloss.
- "glosses" chép đúng các gloss đầu vào, đúng thứ tự.
- Gloss có độ tin cậy < {below} đưa vào uncertain_glosses.
- Nếu không thành câu có nghĩa: nối gloss bằng dấu phẩy, confidence thấp.
- Chỉ trả về JSON:
{{"glosses":[...],"sentence_vi":"...","confidence":0.0,"uncertain_glosses":[...]}}
Ví dụ:
Input: {example_in}
Output: {example_out}"""

MAX_BAD_OUTPUT_CHARS = 600   # cắt bớt đầu ra lỗi gửi lại khi retry (tiết kiệm token)


@dataclass(frozen=True)
class PromptSpec:
    version: str
    template: str            # có {below}; có thể có {example_in} / {example_out}


PROMPTS: dict[str, PromptSpec] = {}


def register_prompt(spec: PromptSpec) -> PromptSpec:
    if spec.version in PROMPTS and PROMPTS[spec.version] != spec:
        raise ValueError(f"prompt {spec.version} đã có với nội dung khác")
    PROMPTS[spec.version] = spec
    return spec


def get_prompt(version: str) -> PromptSpec:
    try:
        return PROMPTS[version]
    except KeyError:
        raise KeyError(f"không có prompt phiên bản '{version}' (có: {sorted(PROMPTS)})") from None


register_prompt(PromptSpec(PROMPT_VERSION, SYSTEM_PROMPT_TEMPLATE))


def system_prompt(uncertain_below: float = 0.6, version: str = PROMPT_VERSION) -> str:
    return get_prompt(version).template.format(below=f"{uncertain_below:g}", example_in=EXAMPLE_INPUT,
                                               example_out=EXAMPLE_OUTPUT)


def format_input(items: Sequence[tuple[str, float]]) -> str:
    return "|".join(f"{g}:{c:.2f}" for g, c in items)


def parse_input(text: str) -> list[tuple[str, float]]:
    """Ngược của format_input (dùng cho mock và CLI). Thiếu ':conf' thì coi là 1.0."""
    out = []
    for part in text.strip().split("|"):
        if not part.strip():
            continue
        g, sep, c = part.rpartition(":")
        out.append((g.strip(), float(c)) if sep else (part.strip(), 1.0))
    return out


def rule_sentence(glosses: Sequence[str]) -> str:
    """Luật đơn giản: nối gloss bằng dấu cách, viết hoa chữ đầu, thêm dấu chấm."""
    text = " ".join(glosses).strip()
    return (text[:1].upper() + text[1:] + ".") if text else ""


def first_messages(items: Sequence[tuple[str, float]], uncertain_below: float,
                   version: str = PROMPT_VERSION) -> list[Message]:
    return [{"role": "system", "content": system_prompt(uncertain_below, version)},
            {"role": "user", "content": format_input(items)}]


def retry_messages(items: Sequence[tuple[str, float]], uncertain_below: float, bad_output: str,
                   errors: Sequence[tuple[str, str, str]], with_error: bool,
                   version: str = PROMPT_VERSION) -> list[Message]:
    """with_error=False (thí nghiệm A): gửi lại đúng yêu cầu ban đầu, không cho LLM biết lỗi gì."""
    base = first_messages(items, uncertain_below, version)
    if not with_error:
        return base
    bad = bad_output if len(bad_output) <= MAX_BAD_OUTPUT_CHARS else bad_output[:MAX_BAD_OUTPUT_CHARS] + "…"
    lines = "\n".join(f"- {field}: {msg}" for _, field, msg in errors[:5])
    return [*base, {"role": "assistant", "content": bad},
            {"role": "user", "content": f"Đầu ra trên sai schema:\n{lines}\nChỉ trả về JSON đúng schema."}]
