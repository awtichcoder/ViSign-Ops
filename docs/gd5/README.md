# GĐ5: giám sát (tracing, dashboard, cảnh báo)

Trạng thái: **xong với LLM mock** (`MOCK_LLM=true`). Mọi số liệu token/chi phí ở đây là của mock (token ước tính
~4 ký tự/token, giá 0). Khi có endpoint thật, chỉ cần điền giá vào `backend/resources/monitoring.toml` (hoặc
`LLM_PRICE_*` trong `.env`), không sửa code.

## 1. Kiến trúc

```
trình duyệt ──JPEG──► máy chủ live (127.0.0.1:8000) ──────────────────────────────────────────┐
  │ client_stats (FPS, đầu-cuối p50/p95)      │ FrameTimeline (chỉ mốc thời gian) mỗi frame       │
  │                                           │ ComposeResult mỗi câu, gloss mỗi lần phát          │
  │                                           ▼                                                     ▼
  │                                    Monitor (trong bộ nhớ)                       Telemetry (OpenTelemetry SDK)
  │                                    p50/p95 theo cửa sổ, tỷ lệ,                  span: frame (lấy mẫu), sentence (mọi câu)
  │                                    token/ngày (logs/monitor_daily.json)          │ sanitize(): bỏ frame/keypoint/khóa
  │                                           │                                      ▼ OTLP/HTTP, chỉ loopback
  │                                    AlertEngine (monitoring.toml)        Arize Phoenix 127.0.0.1:6006 (.venv-phoenix)
  │                                    │ logs/alerts.jsonl (JSON lines)       SQLite ở logs/phoenix, telemetry TẮT
  ◄── tin "alert" (trang live) ────────┤
  /monitor.html ◄── /api/monitor ──────┘ (+ /api/monitor/baselines: parity_*.json, live_e2e.json, logs/webcam_report.md)
```

- **Hai đường số liệu, một nguồn sự kiện.** Monitor nhận *mọi* frame và câu để tính độ trễ, FPS, tỷ lệ bỏ frame và
  cảnh báo. Phoenix nhận trace để xem chi tiết từng span.
- **Chỉ span frame được lấy mẫu; span LLM luôn 100%.** Frame: 1 trace/giây mỗi phiên (`TRACE_FRAME_SAMPLE_S=1`,
  lấy theo thời gian nên không phụ thuộc FPS; frame chậm hơn 1,5 s luôn được trace). Lý do: 15 trace/giây sẽ làm
  Phoenix khó đọc, và số liệu p50/p95 không cần trace. Mọi câu, mọi lần thử LLM (kể cả retry) và mọi fallback đều có
  span: sampler của OpenTelemetry cố định ALWAYS_ON (không đọc `OTEL_TRACES_SAMPLER`), hàng đợi xuất 16 384 span.
  Test: `test_every_llm_attempt_retry_and_fallback_is_traced` (60 câu có retry/fallback, đặt
  `OTEL_TRACES_SAMPLER=always_off` mà số span vẫn đúng bằng số lần thử), `test_only_frame_spans_are_sampled_once_per_second_per_session`,
  `test_live_session_samples_frames_but_traces_every_sentence`.
- **Đo một lần, dựng span sau.** MediaPipe chạy ở luồng riêng, còn gửi WebSocket ở luồng asyncio. Vì vậy mỗi bước chỉ
  ghi mốc `perf_counter` vào `FrameTimeline`. Sau khi gửi xong tin keypoints, cả cây span được dựng lại với đúng mốc
  thời gian. Không cần truyền context qua luồng, và không thêm việc vào vòng MediaPipe.
- **Phoenix ở môi trường riêng** (`.venv-phoenix`) vì nhiều phụ thuộc. `.venv` chính chỉ thêm `opentelemetry-sdk` và
  exporter OTLP/HTTP (`pip check` sạch, không đụng MediaPipe).
- **Không có Phoenix thì vẫn chạy.** Span vẫn tạo nhưng exporter bỏ qua; dashboard và cảnh báo không phụ thuộc Phoenix.

### Cây span

```
frame                     thuộc tính: frame.ts_ms, frame.valid, frame.width/height, stage.<bước>.ms, gloss.emitted
├─ frame.receive          backend nhận -> MediaPipe lấy khỏi ô chờ (độ dài 1)
├─ frame.decode_jpeg
├─ mediapipe
├─ keypoint.validate      cổng xác thực keypoint
├─ keypoint.normalize     chuẩn hóa + nội suy cửa sổ 80 frame   (chỉ frame có suy luận)
├─ recognize.model        LSTM/Transformer                       (chỉ frame có suy luận)
└─ ws.send                chờ hàng gửi + gửi tin keypoints

sentence                  sentence.end_reason (pause|button|max_glosses), input = chuỗi gloss, output = câu
├─ sentence.buffer        gom câu: gloss đầu tiên -> kết thúc câu
├─ compose                compose.source (single|cache|llm|fallback), attempts, errors.format/semantic/call,
│  │                      llm.tokens.input/output, llm.cost_usd, compose.cache_hit
│  ├─ llm.attempt         MỖI lần gọi LLM: openinference.span.kind=LLM, llm.attempt, llm.token_count.*,
│  │                      llm.outcome (ok|format|semantic|call), error.types, input/output (văn bản)
│  └─ compose.fallback    khi hết retry hoặc lỗi gọi API
└─ ws.send                gửi câu cho trình duyệt
```

**Thuộc tính chung trên mọi span** (gắn bằng SpanProcessor, nên span nào cũng có):

| thuộc tính | ví dụ |
|---|---|
| `visign.version` | `lstm-voc3-bootstrap-20261207-1328+prompt-v1+schema-v1` |
| `visign.version.model` / `.prompt` / `.schema` / `.vocab` | gói mô hình, `v1`, `v1`, `4` |
| `llm.backend`, `llm.model` | `mock`/`real`, tên model |
| `validation.level` | `format+semantic` |
| `frame.config.width` / `.height` / `.jpeg_quality` / `.max_fps` | 1280 / 720 / 70 / 15 |

### An toàn dữ liệu trong trace

Mọi thuộc tính đi qua `sanitize()` (`backend/observability/tracing.py`):
- bỏ `bytes`, mảng numpy, dict lồng nhau, và **mọi dãy số dài hơn 32 phần tử** (một bàn tay là 63 số, nên không khối
  keypoint nào lọt qua được, kể cả khi đặt nhầm tên khóa);
- bỏ khóa có tên chỉ nội dung: `frame`, `image`, `jpeg`, `keypoints`, `landmarks`, `pose`, `left_hand`, `right_hand`,
  `face`, `api_key`, `authorization`, `headers`…;
- chuỗi: che khóa API và giá trị header bí mật (`redact`), bỏ hẳn nếu trông như ảnh JPEG/base64;
- `OTEL_ENDPOINT` chỉ nhận 127.0.0.1 / ::1 / localhost; `tools.phoenix_local` luôn đặt `PHOENIX_HOST=127.0.0.1`,
  `PHOENIX_TELEMETRY_ENABLED=false`, `PHOENIX_ALLOW_EXTERNAL_RESOURCES=false`. Mặc định Phoenix BẬT FullStory/Scarf
  (ghi lại phiên dùng giao diện, tức có thể cả nội dung span), nên phải tắt.

Gloss và đầu vào/ra của LLM (văn bản) **có** trong span, vì đó là phần đáng xem nhất khi gỡ lỗi retry. Đây cũng chính
là dữ liệu đã được phép gửi lên LLM. Tắt bằng `TRACE_CAPTURE_TEXT=false`.

Test (`tests/test_monitoring.py`): chạy một phiên live đầy đủ qua WebSocket với khóa API và header bí mật giả, LLM giả
trả lỗi kèm khóa. Sau đó kiểm tra mọi span (thuộc tính, status, event, resource) không chứa khóa, không chứa JPEG/base64
của frame đã gửi, không có khóa thuộc tính bị cấm, không có dãy số > 32 phần tử. Có thêm test riêng cho `sanitize()`
với ndarray keypoint, bytes, base64 JPEG, header Authorization.

## 2. Dashboard

Mở `http://127.0.0.1:8000/monitor.html` (trang live có link "Giám sát"). Trang cập nhật mỗi giây, có các cửa sổ
30 s / 1 phút / 5 phút / 15 phút. Phoenix (`python -m tools.phoenix_local`, rồi mở `http://127.0.0.1:6006`) dùng để
xem từng trace: project `visign-live`. Kịch bản bơm lỗi ghi vào project riêng `visign-drills`.

| nhóm | chỉ số | nguồn |
|---|---|---|
| độ trễ | p50/p95 đầu-cuối frame (backend nhận -> gửi xong keypoints), đầu-cuối đo ở trình duyệt (chụp frame -> nhận lại keypoints của chính frame đó), ghép câu (kết thúc câu -> có câu), từng bước (chờ, giải mã, MediaPipe, xác thực, chuẩn hóa, mô hình, chờ gửi, gửi) | Monitor |
| FPS, frame | FPS xử lý / nhận / camera / gửi; tỷ lệ frame bỏ ở backend; frame bỏ ở trình duyệt; lỗi giải mã | Monitor + client_stats |
| LLM | tỷ lệ pass schema lần đầu, retry mỗi câu, lỗi format / semantic / gọi (đếm theo lần thử), loại lỗi hay gặp, tỷ lệ fallback, tỷ lệ cache hit (trên câu ≥ 2 gloss), nguồn câu | Monitor |
| token, chi phí | token vào/ra, token và chi phí ước tính mỗi câu (và mỗi câu có gọi LLM), token/chi phí hôm nay với thanh so với ngưỡng | Monitor + bảng giá |
| mốc so sánh | cột "mốc webcam" (`logs/webcam_report.md`, phiên webcam thật ngày 07/12) và "mốc camera giả" (`docs/gd4/live_e2e.json`) cho từng bước; MediaPipe Python CPU từ `docs/gd4/parity_*.json` | `/api/monitor/baselines` |
| cảnh báo | đang bật (biểu tượng + chữ + màu), bảng quy tắc (số lần đã bật), nhật ký bật/tắt | AlertEngine |

**Bảng giá** (`[pricing.models."<OPENAI_MODEL>"]` trong `monitoring.toml`, USD / 1 triệu token). `LLM_PRICE_*` trong
`.env`, nếu > 0, được ưu tiên. Model chưa có giá thì chi phí ghi 0 và dashboard ghi rõ "chưa có giá trong cấu hình".
Mình không tự điền giá model thật vì không kiểm chứng được bảng giá hiện hành của endpoint.

**Ảnh chụp khi chạy camera giả.** Ảnh sinh bằng `python -m tools.monitor_screenshot`: MediaPipe thật, gói mô hình
thật, camera giả của Chrome phát lại video QIPEDC, LLM mock có bơm lỗi xen kẽ
`ok,bad_json,ok,reinterpret,ok,ok,api_error`. Không chụp trang live vì trang đó có video tham chiếu.

Lúc chụp (75 s, cửa sổ 5 phút): camera 30 FPS, trình duyệt gửi 11,2 FPS, backend xử lý 8,8 FPS, MediaPipe p50 khoảng
92 ms, frame bỏ 26%. Đầu-cuối frame p95 khoảng 200 ms, đo ở trình duyệt p95 khoảng 250 ms. Có 10 câu: 3 qua LLM,
2 cache, 5 câu 1 gloss; 1 lỗi format, 1 lỗi semantic. Cảnh báo đã bật: `mediapipe_slow` (máy chậm thật),
`frame_drop_rate`, `retry_rate` (do kịch bản mock cố ý sai xen kẽ).

Hai lỗi phép đo đã sửa trong script chụp: (1) trang live và dashboard phải ở hai cửa sổ khác nhau. Nếu chung một cửa sổ,
Chrome headless gần như ngừng đưa frame camera vào tab live (camera giả còn khoảng 1,8 FPS). (2) Nút "5 phút" phải
khớp chính xác (trước đó khớp cả "15 phút").

![Dashboard khi chạy camera giả](dashboard_fake_camera.png)

![Phoenix: danh sách trace của project visign-live](phoenix_traces.png)

![Phoenix: một trace câu: llm.attempt 1 sai semantic (✗), retry kèm lỗi, llm.attempt 2 đúng](phoenix_sentence_trace.png)

Số liệu lúc chụp: [dashboard_fake_camera.json](dashboard_fake_camera.json).

## 3. Cảnh báo

Quy tắc nằm trong `backend/resources/monitoring.toml`. File được đọc bằng Pydantic: sai tên trường hoặc trùng `id` là
lỗi ngay khi khởi động. Mỗi quy tắc là một điều kiện có trạng thái: **bật** khi điều kiện chuyển sang đúng, **tắt**
khi hết đúng.

Chống bật/tắt liên tục (thấy ở hai ảnh chụp đầu tiên, `mediapipe_slow` bật/tắt 3–4 lần trong một phút):
- **Chưa đủ mẫu tối thiểu thì không được bật**, nhưng cảnh báo đang bật không tắt chỉ vì thiếu mẫu. Ở FPS thấp, số
  mẫu trong cửa sổ dao động 9–10 quanh `min_samples = 10`.
- **`resolve_after_s`**: chỉ tắt khi điều kiện đã hết đúng *liên tục* ngần ấy giây. Đặt 10 s cho 4 quy tắc theo frame
  (độ trễ đầu-cuối, MediaPipe, frame bỏ), vì MediaPipe p50 trên máy này dao động quanh 60 ms (54 ↔ 95 ms).
- Sau khi sửa, ảnh chụp 75 s: `mediapipe_slow` bật **1 lần** và giữ nguyên. Có test cho cả hai trường hợp. Mỗi lần chuyển trạng thái ghi một dòng JSON vào `logs/alerts.jsonl` (kèm phiên bản, llm_backend, mức
xác thực), hiện ở dashboard và đẩy tin `alert` tới trang live. Chưa gửi Slack hay email.

| id | điều kiện mặc định | mức |
|---|---|---|
| `e2e_frame_latency` | đầu-cuối frame p95 trong 10 s > 1500 ms (≥ 3 mẫu); tắt sau 10 s ổn định | nghiêm trọng |
| `e2e_client_latency` | đầu-cuối đo ở trình duyệt p95 trong 10 s > 1500 ms (≥ 3 báo cáo); tắt sau 10 s ổn định | nghiêm trọng |
| `e2e_sentence_latency` | ghép câu (kết thúc câu -> có câu) lớn nhất trong 60 s > 1500 ms | nghiêm trọng |
| `mediapipe_slow` | MediaPipe p50 trong 10 s > 60 ms (≥ 10 frame); tắt sau 10 s ổn định | cảnh báo |
| `frame_drop_rate` | frame bỏ ở backend / frame nhận trong 10 s > 30% (≥ 30 frame); tắt sau 10 s ổn định | cảnh báo |
| `validation_error_repeat` | cùng một loại lỗi xác thực (format/semantic) ở 3 lần thử LLM liên tiếp | cảnh báo |
| `retry_rate` | retry trung bình mỗi câu có gọi LLM trong 5 phút > 0,5 (≥ 3 câu) | cảnh báo |
| `fallback_streak` | 3 câu liên tiếp dùng fallback (câu LLM thành công đặt lại về 0) | nghiêm trọng |
| `gloss_repeat` | cùng một gloss được phát > 4 lần trong 10 s | cảnh báo |
| `daily_tokens` | tổng token (vào + ra) trong ngày > 200 000 | cảnh báo |

Cách chọn ngưỡng (TẠM THỜI, chỉnh trong TOML):
- **1,5 s đầu-cuối**: theo yêu cầu. Ba quy tắc đo ba đoạn khác nhau: chỉ backend, cả mạng và trình duyệt, ghép câu.
  Như vậy khi cảnh báo bật là biết ngay đoạn nào chậm.
- **MediaPipe 60 ms, frame bỏ 30%**: theo yêu cầu. Lưu ý mốc webcam ngày 07/12 đã vượt cả hai ngưỡng (MediaPipe p50
  88,5 ms, bỏ 33%), nên trên máy này hai cảnh báo này sẽ bật khi máy chạy chậm (pin, chế độ tiết kiệm). Đó đúng là điều
  cảnh báo muốn báo.
- **retry > 0,5/câu trong 5 phút**: một LLM ổn định gần như không retry. 0,5 nghĩa là cứ hai câu có một câu sai schema.
- **gloss > 4 lần/10 s**: ký bình thường khoảng 1 gloss/giây và hiếm khi lặp một từ quá 2–3 lần trong một câu.
- **200 000 token/ngày**: mỗi câu mock khoảng 240 token, nên ngưỡng này tương đương khoảng 800 câu có gọi LLM.

Mỗi quy tắc có test riêng với đồng hồ giả: chưa đủ điều kiện thì không bật, vừa đủ thì bật, hết điều kiện thì tắt,
và mỗi lần chuyển trạng thái ghi đúng một dòng log.

## 4. Kịch bản bơm lỗi (dùng cho thí nghiệm C)

`python -m tools.alert_drills --repeat 3` chạy máy chủ live thật và một camera giả gửi frame qua WebSocket như trình
duyệt (15 FPS, báo client_stats mỗi giây, bấm "kết thúc câu" sau mỗi 2 gloss). MediaPipe, mô hình nhận dạng và LLM là
bản giả điều khiển được, để biết chính xác lúc lỗi xuất hiện. Mỗi kịch bản chạy bình thường 8 s; cảnh báo nào bật
trong 8 s này bị ghi là báo động giả. Sau đó bơm lỗi và đo thời gian tới lúc cảnh báo đích bật.

Kết quả: [alert_drills.md](alert_drills.md) (bảng) và [alert_drills.json](alert_drills.json) (từng lần chạy).
**Tỷ lệ báo động giả hiện chỉ đo trên camera giả** (MediaPipe và mô hình giả, nhịp frame đều, máy không bận việc khác).
Webcam thật có ánh sáng, chuyển động, FPS dao động và máy bận hơn, nên tỷ lệ báo động giả (nhất là `mediapipe_slow` và
`frame_drop_rate`) **cần đo lại trên webcam thật** trước khi tin vào ngưỡng: chạy vài phiên ký bình thường, đếm cảnh
báo bật trong `logs/alerts.jsonl`.

Lần chạy cuối (code đã có chống nhấp nháy): 30/30 lần cảnh báo đích bật, không có báo động giả. Thời gian phát hiện
trung vị từ 2,1 s (cùng lỗi lặp 3 lần) tới 7,4 s (retry/câu); `daily_tokens` bật ngay khi tổng vượt ngưỡng.

Lỗi của chính script đo, đã sửa: lần chạy đầu cho một số đo lạ (cảnh báo "cùng lỗi lặp 3 lần" bật sau 37,8 s, trong khi
các lần khác khoảng 2 s). Nguyên nhân là kịch bản sau bắt đầu khi máy chủ của kịch bản trước chưa tắt hẳn: phiên cũ (có
MediaPipe giả chậm 1,6 s) vẫn chạy song song, làm sai số đo và ghi vào thư mục tạm đã bị xóa. Bây giờ mỗi kịch bản chờ
máy chủ tắt hẳn (join luồng, tối đa 30 s, quá thì báo lỗi) rồi mới sang kịch bản sau. Từ đó số đo ổn định giữa các vòng.

## 5. Lệnh

```powershell
pip install -r backend\requirements.txt
python -m venv .venv-phoenix; .venv-phoenix\Scripts\python -m pip install arize-phoenix
cd frontend; npm run build; cd ..
python -m tools.phoenix_local           # Phoenix http://127.0.0.1:6006
python -m backend.live                  # http://127.0.0.1:8000 và /monitor.html
python -m tools.alert_drills --repeat 3
python -m tools.monitor_screenshot
```

Biến `.env` mới (để trống = mặc định): `TRACING_ENABLED`, `OTEL_ENDPOINT`, `OTEL_PROJECT`, `TRACE_FRAME_SAMPLE_S`,
`TRACE_CAPTURE_TEXT`, `MONITORING_CONFIG_PATH`, `ALERT_LOG_PATH`.

## 6. Chưa làm / giới hạn

- Số liệu LLM là của **mock**: tỷ lệ pass, retry, token, chi phí thật chỉ có sau khi cấu hình endpoint (đang chờ cách
  truyền `ACTOR_AUTHORIZATION`/`TRANSPORT`).
- Đầu-cuối đo ở trình duyệt là độ trễ khứ hồi của frame (chụp -> keypoints về). Nó chưa gồm thời gian vẽ khung xương.
- Monitor giữ số liệu trong bộ nhớ (15 phút). Khởi động lại máy chủ thì mất, trừ token/chi phí theo ngày. Lịch sử dài
  hơn xem trong Phoenix.
- Chưa có kênh Slack/email (theo yêu cầu).
- Tỷ lệ báo động giả mới đo trên camera giả (mục 4); cần đo lại trên webcam thật.
