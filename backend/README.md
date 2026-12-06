# Backend

| phần | giai đoạn | nội dung |
|---|---|---|
| `schemas/`, `keypoints/`, `validation_log.py`, `vocab.py` | GĐ1 | KeypointFrame, chuẩn hóa, log lỗi xác thực, từ điển 30 từ |
| `recognition/` | GĐ2 | mô hình nhận dạng, gói mô hình, nhận dạng trực tuyến, GlossPrediction |
| `config.py`, `llm/`, `compose/`, `llm_ping.py` | GĐ3 | cấu hình .env, LLMClient, ghép câu |

## GĐ3: ghép câu bằng LLM

```powershell
pip install -r backend\requirements.txt
copy .env.example .env          # nếu chưa có .env

python -m backend.compose "chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55"
python -m backend.compose --mock --faults bad_json,reinterpret,ok "vui mừng:0.9|bạn:0.8"   # xem retry
python -m backend.llm_ping      # kiểm tra kết nối endpoint thật (1 yêu cầu ngắn)
```

### Cấu hình (`config.py`, pydantic-settings)
- Đọc `.env` ở thư mục gốc. Danh sách biến và ý nghĩa xem `.env.example`.
- **`MOCK_LLM` mặc định là `true`**: thiếu biến này thì không gọi API thật. Muốn gọi endpoint thật, đặt
  `MOCK_LLM=false`.
- Khóa API và giá trị header phụ là `SecretStr`: in ra chỉ thấy `**********`. Lỗi cấu hình không in giá trị
  (`hide_input_in_errors`). Thông báo lỗi từ endpoint được lọc khóa qua `redact()`.
- `OPENAI_ACTOR_AUTHORIZATION`, `OPENAI_TRANSPORT`: **chưa dùng**, đang chờ bên cung cấp endpoint trả lời.
  Nếu đó là header, chỉ cần khai báo trong `.env`, không sửa code:
  `LLM_EXTRA_HEADERS={"Ten-Header": "gia-tri"}`.
  Kiểm tra bằng `python -m backend.llm_ping --with-extra-headers`.

### LLMClient (`llm/`)
- `LLMClient` bọc một `ChatBackend`: `OpenAIBackend` (SDK OpenAI, `base_url` lấy từ cấu hình) hoặc
  `MockBackend`. Muốn đổi nhà cung cấp thì viết backend mới, không phải sửa code ghép câu.
- Mặc định `temperature=0`, `max_tokens=150`, `response_format=json_object`. Nếu endpoint từ chối
  `response_format`, client tự tắt nó và gọi lại.
- Mỗi lần gọi trả về `LLMResult` gồm token vào/ra, độ trễ, chi phí ước tính (theo `LLM_PRICE_*`) và mã HTTP.
  Các số này sẽ được ghi vào trace ở GĐ5.
- `MockBackend` trả JSON hợp lệ theo luật. `LLM_MOCK_FAULTS` bơm lỗi theo kịch bản: `bad_json`,
  `wrong_gloss`, `missing_field`, `extra_field`, `reinterpret`, `bad_confidence`, `api_error`. Dùng cho test
  và cho thí nghiệm A mà không tốn token.

### Ghép câu (`compose/`)
Mỗi bước bên dưới đều nhằm tiết kiệm token trước khi phải gọi LLM:

| bước | khi nào | gọi LLM? |
|---|---|---|
| `SentenceBuffer` | gom gloss; kết thúc câu khi dừng ký > 1.5 s, bấm nút, hoặc đủ 12 gloss | — |
| 1 gloss | trả thẳng gloss, viết hoa chữ đầu | không |
| cache | cùng chuỗi gloss, cùng các gloss "không chắc", cùng prompt và model | không |
| LLM + `SignTranslation` | xác thực; lỗi thì retry tối đa 3 lần, gửi kèm đầu ra lỗi và thông báo ngắn | có |
| fallback | vẫn lỗi sau 3 lần retry, hoặc lỗi mạng/HTTP: nối gloss theo luật, confidence thấp | — |

**`SignTranslation`** (`schemas/translation.py`) kiểm tra hai tầng:
- Nội tại:
  - đủ đúng 4 trường, không có trường thừa;
  - gloss thuộc từ điển;
  - `confidence` là số trong [0, 1], không nhận chuỗi;
  - `uncertain_glosses` ⊆ `glosses`.
- So với đầu vào:
  - `glosses` đúng chuỗi đầu vào, đúng thứ tự;
  - `uncertain_glosses` đúng các gloss có độ tin cậy < 0.6;
  - mỗi gloss xuất hiện trong câu (chính nó hoặc biến thể của nó: "má" cho "mẹ", "5" cho "năm"…);
  - câu không chứa khái niệm bị cấm suy diễn ("cảm ơn", "ngày mai"…).

  Bảng biến thể và bảng từ cấm nằm ở `resources/gloss_rules.json`.

**Log lỗi xác thực:** `logs/compose_validation.jsonl`, mỗi lỗi một dòng gồm thời điểm, phiên bản prompt,
lần thử, loại lỗi, trường bị lỗi và đầu ra gốc.

**Prompt:** `compose/prompt.py`, phiên bản `v1`. Prompt ngắn, có đúng 1 ví dụ, chỉ dùng từ trong từ điển 30 từ
(có test kiểm tra), và có quy tắc *"vui mừng" không được dịch thành "cảm ơn"*.
