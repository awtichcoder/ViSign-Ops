"""Cấu hình đọc từ .env bằng pydantic-settings.

Quy tắc bảo mật:
- Khóa API và giá trị header phụ là SecretStr: repr/str/log chỉ hiện "**********".
- Không bao giờ in giá trị cấu hình bí mật ra log hay trace. Thông báo lỗi từ endpoint được lọc
  qua `redact()` trước khi in hoặc ghi.
- OPENAI_ACTOR_AUTHORIZATION và OPENAI_TRANSPORT CHƯA được dùng (chờ bên cung cấp endpoint trả lời
  cách truyền). Khi biết, chỉ cần khai báo header qua LLM_EXTRA_HEADERS trong .env, không sửa code.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = ROOT / ".env"
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8",
        extra="ignore",            # biến khác trong .env (kể cả ACTOR_AUTHORIZATION/TRANSPORT) bị bỏ qua
        case_sensitive=False,
        env_ignore_empty=True,      # "LLM_MAX_TOKENS=" (để trống như .env.example) -> dùng mặc định
        hide_input_in_errors=True,  # lỗi cấu hình KHÔNG in giá trị (có thể là khóa/header bí mật)
    )

    # --- endpoint tương thích OpenAI --------------------------------------------------------------
    openai_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_model: str | None = None
    # Header phụ, JSON object: LLM_EXTRA_HEADERS={"X-Ten-Header": "gia-tri"}. Mặc định rỗng.
    # NoDecode: để validator bên dưới tự parse JSON và báo lỗi KHÔNG kèm giá trị
    llm_extra_headers: Annotated[dict[str, SecretStr], NoDecode] = Field(default_factory=dict)

    # --- chế độ giả lập: mặc định BẬT để không vô tình tốn token khi .env chưa khai báo ------------
    mock_llm: bool = True
    # Kịch bản lỗi cho mock, theo thứ tự từng lần gọi rồi lặp lại: ok, bad_json, wrong_gloss, missing_field,
    # extra_field, reinterpret, api_error. Ví dụ "bad_json,ok". Rỗng = luôn ok.
    llm_mock_faults: str = ""

    # --- tham số gọi --------------------------------------------------------------------------
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=150, gt=0)
    # một số endpoint/model mới chỉ nhận max_completion_tokens
    llm_max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    # model có suy luận (reasoning): token suy luận tính vào đầu ra và vào giới hạn llm_max_tokens, nên phải tăng giới hạn đó.
    # Để trống = không gửi tham số, nhà cung cấp tự chọn mức mặc định
    llm_reasoning_effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    llm_json_mode: bool = True              # response_format=json_object; tự tắt nếu endpoint từ chối
    llm_timeout_s: float = Field(default=20.0, gt=0)
    llm_http_retries: int = Field(default=1, ge=0)   # retry tầng HTTP (mạng, 429, 5xx) của SDK

    # --- ghép câu -------------------------------------------------------------------------------
    compose_max_retries: int = Field(default=3, ge=0)      # retry khi lỗi parse/xác thực
    compose_retry_with_error: bool = True                  # gửi kèm thông báo lỗi khi retry
    compose_uncertain_below: float = Field(default=0.6, ge=0.0, le=1.0)
    compose_cache_size: int = Field(default=512, ge=0)
    compose_cache_path: Path | None = None                 # đặt để giữ cache qua các lần chạy
    compose_log_path: Path = ROOT / "logs" / "compose_validation.jsonl"
    # format = chỉ kiểm JSON/kiểu/trường; format+semantic = thêm kiểm câu đủ gloss và không suy diễn ý cấm
    validation_level: Literal["format", "format+semantic"] = "format+semantic"

    # --- live (GĐ4): máy chủ CHỈ chạy cục bộ ----------------------------------------------------------
    # frame camera đi qua máy chủ này, nên chỉ được bind loopback (127.0.0.1 / ::1 / localhost), không 0.0.0.0
    live_host: str = "127.0.0.1"
    live_port: int = Field(default=8000, ge=1024, le=65535)
    live_width: int = Field(default=1280, ge=160, le=1920)         # trình duyệt thu nhỏ frame về cỡ này (docs/gd4)
    live_height: int = Field(default=720, ge=90, le=1080)
    live_jpeg_quality: int = Field(default=90, ge=30, le=100)   # q90: chọn ở GĐ4 (docs/gd4/README.md mục 4)
    live_max_fps: float = Field(default=15.0, gt=0, le=60)          # trình duyệt gửi tối đa ngần này frame/giây
    live_max_frame_kb: int = Field(default=512, ge=16)              # frame lớn hơn bị từ chối
    live_bundle: Path | None = None              # gói mô hình; None = gói LSTM mới nhất (lựa chọn TẠM THỜI ở GĐ2)
    live_trace_path: Path = ROOT / "logs" / "live_trace.jsonl"
    # số phiên (camera) chạy cùng lúc. 1 = như GĐ4 (một camera); công cụ phát lại lưu lượng GĐ6 đặt cao hơn
    live_max_sessions: int = Field(default=1, ge=1, le=64)
    live_keypoint_log_path: Path = ROOT / "logs" / "validation_errors.jsonl"

    # --- chi phí ước tính (USD / 1 triệu token). 0 = chưa biết giá -> chi phí ghi 0 ------------
    llm_price_input_per_1m: float = Field(default=0.0, ge=0.0)
    llm_price_output_per_1m: float = Field(default=0.0, ge=0.0)

    # --- giám sát (GĐ5): trace OpenTelemetry -> Arize Phoenix CHẠY CỤC BỘ; quy tắc cảnh báo + bảng giá trong file TOML ----
    tracing_enabled: bool = True
    # endpoint OTLP/HTTP của Phoenix; chỉ nhận địa chỉ loopback (trace không rời khỏi máy)
    otel_endpoint: str = "http://127.0.0.1:6006/v1/traces"
    otel_project: str = "visign-live"               # tên project hiển thị trong Phoenix
    # chỉ span FRAME được lấy mẫu: 1 trace / N giây mỗi phiên (0 = không trace frame; frame chậm > 1,5 s luôn được trace).
    # Span câu, mọi lần thử LLM, retry, fallback: luôn 100%.
    trace_frame_sample_s: float = Field(default=1.0, ge=0)
    trace_capture_text: bool = True                 # gloss + đầu vào/ra LLM (văn bản) trong span; KHÔNG BAO GIỜ có frame/keypoint
    monitoring_config_path: Path = ROOT / "backend" / "resources" / "monitoring.toml"
    alert_log_path: Path = ROOT / "logs" / "alerts.jsonl"
    monitor_state_path: Path = ROOT / "logs" / "monitor_daily.json"     # token/chi phí theo ngày, giữ qua các lần chạy

    # --- phát hành (GĐ6): stable/canary = gói mô hình + prompt + schema; ngưỡng rollback trong file TOML ------------
    release_config_path: Path = ROOT / "backend" / "resources" / "releases.toml"
    release_state_path: Path = ROOT / "logs" / "release_state.json"    # canary đã rollback thì khởi động lại vẫn tắt
    rollback_log_path: Path = ROOT / "logs" / "rollbacks.jsonl"
    release_gate_dir: Path = ROOT / "logs" / "release_gate"            # kết quả cổng phát hành (tools.release_gate)

    @field_validator("otel_endpoint")
    @classmethod
    def _otel_loopback_only(cls, v: str) -> str:
        from urllib.parse import urlparse

        host = (urlparse(v).hostname or "").lower()
        if host not in LOOPBACK_HOSTS:
            raise ValueError("OTEL_ENDPOINT chỉ được trỏ về máy này (127.0.0.1 / ::1 / localhost): trace không gửi ra ngoài")
        return v

    @field_validator("llm_extra_headers", mode="before")
    @classmethod
    def _parse_headers(cls, v: object) -> object:
        if v is None or (isinstance(v, str) and not v.strip()):
            return {}
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except json.JSONDecodeError as e:
                # không đưa giá trị vào thông báo lỗi (có thể chứa bí mật)
                raise ValueError(f"LLM_EXTRA_HEADERS phải là JSON object hợp lệ (lỗi ở vị trí {e.pos})") from None
        if not isinstance(v, dict) or not all(isinstance(k, str) and isinstance(x, str) for k, x in v.items()):
            raise ValueError("LLM_EXTRA_HEADERS phải là JSON object {\"tên\": \"giá trị\"} với giá trị là chuỗi")
        return v

    @field_validator("live_host")
    @classmethod
    def _loopback_only(cls, v: str) -> str:
        if v.strip().lower() not in LOOPBACK_HOSTS:
            raise ValueError("LIVE_HOST chỉ được là 127.0.0.1, ::1 hoặc localhost: frame camera không được lộ ra mạng")
        return v.strip().lower()

    @property
    def secrets(self) -> list[str]:
        """Mọi giá trị bí mật, để redact() lọc khỏi thông báo lỗi."""
        out = [s.get_secret_value() for s in self.llm_extra_headers.values()]
        if self.openai_api_key is not None:
            out.append(self.openai_api_key.get_secret_value())
        return [s for s in out if s]

    def require_endpoint(self) -> None:
        missing = [n for n, v in (("OPENAI_API_KEY", self.openai_api_key), ("OPENAI_BASE_URL", self.openai_base_url),
                                  ("OPENAI_MODEL", self.openai_model)) if not v]
        if missing:
            raise ValueError(f"Thiếu biến trong .env: {', '.join(missing)} (hoặc đặt MOCK_LLM=true)")


_KEY_PATTERNS = [re.compile(r"sk-[A-Za-z0-9_\-]{8,}"), re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-]{8,}")]


def redact(text: str, secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Xóa khóa và giá trị bí mật khỏi chuỗi trước khi in/ghi log."""
    for s in sorted(secrets, key=len, reverse=True):
        if s:
            text = text.replace(s, "***")
    text = _KEY_PATTERNS[0].sub("sk-***", text)
    return _KEY_PATTERNS[1].sub(r"\1***", text)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
