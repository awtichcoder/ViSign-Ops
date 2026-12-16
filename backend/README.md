# Backend

| phần | giai đoạn | nội dung |
|---|---|---|
| `schemas/`, `keypoints/`, `validation_log.py`, `vocab.py` | GĐ1 | KeypointFrame, chuẩn hóa, log lỗi xác thực, từ điển 30 từ |
| `recognition/` | GĐ2 | mô hình nhận dạng, gói mô hình, nhận dạng trực tuyến, GlossPrediction |
| `config.py`, `llm/`, `compose/`, `llm_ping.py` | GĐ3 | cấu hình .env, LLMClient, ghép câu |
| `live/`, `keypoints/message.py` | GĐ4 | máy chủ live cục bộ: frame JPEG -> MediaPipe -> gloss -> câu |
| `release/`, `resources/releases.toml` | GĐ6 | phiên bản (gói + prompt + schema), cổng kiểm tra trước phát hành (`gate.py`, chấm bằng `tools.release_gate`), canary theo phiên, so sánh với stable, rollback tự động/thủ công, CLI `python -m backend.release` ([docs/gd6](../docs/gd6/README.md)) |
| `observability/`, `resources/monitoring.toml` | GĐ5 | trace OpenTelemetry (-> Phoenix cục bộ), Monitor cho dashboard, cảnh báo theo quy tắc, bảng giá token ([docs/gd5](../docs/gd5/README.md)) |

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
  `response_format` hoặc `temperature`, client tự tắt tham số đó và gọi lại; nếu endpoint đòi `max_completion_tokens` thì client tự đổi.
- Model luôn suy luận: đặt `LLM_REASONING_EFFORT` (low, medium, …) và tăng `LLM_MAX_TOKENS` (đề nghị 2000), vì token suy luận tính vào
  giới hạn này. Câu trả lời bị cắt được đánh dấu `truncated`.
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

**`SignTranslation`** (`schemas/translation.py`) chia lỗi thành hai nhóm:

| nhóm | lỗi | luôn chạy? |
|---|---|---|
| **format** (JSON/kiểu/trường) | JSON hỏng; thiếu hoặc thừa trường; gloss ngoài từ điển; `confidence` không phải số trong [0, 1]; `uncertain_glosses` ⊄ `glosses`; `glosses` không chép đúng chuỗi đầu vào; `uncertain_glosses` không đúng các gloss < 0.6 | có |
| **semantic** (nghĩa của câu) | `gloss_missing_in_sentence`: câu thiếu ý của một gloss; `reinterpretation`: câu có khái niệm bị cấm ("cảm ơn", "ngày mai"…) | chỉ khi `VALIDATION_LEVEL=format+semantic` (mặc định) |

Lỗi gọi API (mạng/HTTP) thuộc nhóm thứ ba, `call`.

Cách viết được chấp nhận nằm trong **file từ điển** `resources/vocab.json`, không hard-code:
- `accepted` của từng gloss: "má" cho "mẹ", "ăn"/"món ăn" cho "đồ ăn", "khỏe" cho "sức khỏe", "tháng sau" cho "tháng"…
- `number`: gloss số đếm được chấp nhận cả chữ và chữ số ("hai" hoặc "2"). Chuỗi số liền nhau được ghép
  thành một số ("mười" + "hai" = "12", "hai" + "mười" = "20").
- `forbidden` của từng gloss và `forbidden_global`: khái niệm hay bị suy diễn sang, cấm xuất hiện trong câu.

So khớp không phân biệt hoa/thường và vị trí dấu thanh ("khỏe" = "khoẻ").

**Log lỗi xác thực:** `logs/compose_validation.jsonl`, mỗi lỗi một dòng gồm:
- thời điểm, lần thử;
- `category` (format | semantic | call), loại lỗi, trường bị lỗi, đầu ra gốc;
- nhãn chạy: `llm_backend` (mock | real), `model`, `prompt_version`, `validation_level`.

Các nhãn chạy này cũng có trong `ComposeResult.trace_attributes()`, sẽ được gắn vào span ở GĐ5.

**Prompt:** `compose/prompt.py`, phiên bản `v1`. Prompt ngắn, có đúng 1 ví dụ, chỉ dùng từ trong từ điển 30 từ
(có test kiểm tra), và có quy tắc *"vui mừng" không được dịch thành "cảm ơn"*.

## GĐ4: máy chủ live (`live/`)

```powershell
cd frontend; npm install; npm run build; cd ..
python -m backend.live          # mở http://127.0.0.1:8000
```

- **Chỉ chạy cục bộ.**
  - `LIVE_HOST` chỉ nhận `127.0.0.1`, `::1` hoặc `localhost`, kiểm tra cả ở cấu hình lẫn lúc chạy.
  - Header `Host` phải là máy cục bộ (chống DNS rebinding).
  - WebSocket chỉ nhận `Origin` là trang trên máy cục bộ.
  - Mỗi lúc chỉ một phiên camera.
- **Frame chỉ nằm trong bộ nhớ.**
  - Không ghi đĩa.
  - Không đưa nội dung frame vào log, trace hay tin nhắn gửi về.
  - Lỗi giải mã chỉ ghi số byte.
- **Không dồn frame**, chặn ở hai đầu:
  - Trình duyệt không gửi frame mới khi frame trước chưa đi hết. Frame bị bỏ được đếm là `skipped`.
  - Backend có `LatestSlot`, hàng đợi độ dài 1: MediaPipe chạy ở luồng riêng và luôn lấy frame mới nhất.
  - Số frame bị bỏ ghi vào trace mỗi câu: `frames.dropped`, `frames.dropped_since_last`, `client.skipped`.
- **Các bước xử lý mỗi frame:**
  1. JPEG được giải mã rồi đưa qua MediaPipe Python, đúng bản đã dùng để trích dữ liệu huấn luyện.
  2. `KeypointValidator` kiểm tra keypoint.
  3. `OnlineRecognizer` dùng gói LSTM mới nhất hoặc `LIVE_BUNDLE` để ra gloss.
  4. `SentenceBuffer` gom gloss, kết thúc câu khi dừng ký 1,5 s hoặc bấm nút.
  5. `SentenceComposer` ghép câu ở luồng riêng, nên LLM chậm không làm chặn MediaPipe.
- **Trace:** `logs/live_trace.jsonl`, mỗi câu một dòng. Gồm thuộc tính ghép câu (`llm.backend`, model, prompt,
  mức xác thực, token, chi phí) cộng số liệu pipeline (frame nhận, xử lý, bỏ; FPS; MediaPipe ms).
- **Cùng pipeline khi quay dữ liệu:** `data_collection/record.py` dùng `live.frames` và `live.pipeline`: cùng cỡ frame,
  cùng JPEG, cùng FPS tối đa, cùng cách bỏ frame cũ.
