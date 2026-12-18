# Cầu nối ViSign Ops → ObservantAI

ObservantAI (repo của Khoa) là agent giám sát chỉ đọc: model nhỏ (qwen3 4B qua Ollama) gọi 4 tool `check_health`,
`get_metrics`, `get_recent_logs`, `get_overview` rồi diễn đạt lại kết quả. Thư mục này là phần **phía ViSign** của kế
hoạch ghép: 4 tool cùng tên, cùng hình dạng output, nhưng đọc nguồn số liệu thật của ViSign.

| tool | bản web của ObservantAI đọc | bản ViSign đọc |
|---|---|---|
| `check_health` | `GET /health` | `GET /health` (mới thêm vào `backend/live/server.py`) |
| `get_metrics` | `/metrics` Prometheus theo path | `GET /api/monitor`, rút gọn còn khoảng 1 KB (bản gốc khoảng 9 KB) |
| `get_recent_logs` | log JSON từng request | `logs/alerts.jsonl` (bật/tắt cảnh báo) |
| `get_overview` | ok / warn / crit theo 5xx và chậm, lần request_id | ok / warn / crit theo mức cảnh báo, kèm `stage_origin_hint` |

Vì sao không dùng thẳng bản web: ViSign là một tiến trình xử lý luồng camera, không có request HTTP để đếm, không có
`request_id` đi qua nhiều service. Sự cố của nó nằm ở **khâu**: MediaPipe chậm, mạng hoặc trình duyệt, camera gửi nhanh
quá, LLM trả sai JSON, mô hình nhận dạng bị kẹt.

## GET /health

```json
{"status": "ok", "service": "visign",
 "checks": {"model": "ok", "llm": "mock", "session": "idle", "alerts_active": 0}}
```

- `status` là `degraded` khi có cảnh báo mức critical đang bật (thêm `checks.alerts_critical`) hoặc không nạp được mô hình
  hay LLM. Cảnh báo warning không làm `degraded`.
- `llm` là `mock` hoặc `real`. Không gọi LLM, không mở phiên, không tốn tiền.

## Gợi ý khâu gốc (code kết luận, LLM diễn đạt)

`stage_origin_hint` trong `get_overview` rút ra từ cảnh báo đang bật và số liệu từng khâu:

| cảnh báo | điều kiện thêm | gợi ý |
|---|---|---|
| `e2e_frame_latency` | MediaPipe p50 > 60 ms | chậm do MediaPipe (máy chậm), không phải mạng hay LLM |
| `e2e_frame_latency` | MediaPipe không chậm | nêu khâu có p50 lớn nhất |
| `mediapipe_slow` | không có `e2e_frame_latency` | dấu hiệu sớm, chưa phải sự cố |
| `e2e_client_latency` | không có `e2e_frame_latency` | nghẽn ở mạng hoặc trình duyệt |
| `frame_drop_rate` | không khâu nào chậm | camera gửi nhanh quá, giảm `max_fps` |
| `fallback_streak`, `validation_error_repeat` | | LLM hoặc prompt sai, kèm loại lỗi hay gặp |
| `retry_rate` | | LLM phải thử lại nhiều |
| `e2e_sentence_latency` | LLM không lỗi | LLM phản hồi chậm |
| `gloss_repeat` | | mô hình nhận dạng bị kẹt |
| `daily_tokens` | | chuyện chi phí, không phải sự cố (không làm `warn`) |

## Khoa dùng thế nào

1. Thêm khối trong [services.visign.yaml](services.visign.yaml) vào file services của ObservantAI.
2. Trong `app/services.py` đọc thêm khóa `kind` (mặc định `web`). Trong `app/tools.py`, khi service có
   `kind == "visign_live"` thì gọi hàm tương ứng ở đây thay cho bản web:
   ```python
   from integrations.observant_ai import visign_tools as vt   # hoặc chép visign_tools.py sang repo ObservantAI
   await vt.check_health(service.url)
   await vt.get_metrics(service.url, minutes=args.minutes)
   await vt.get_recent_logs(service.log_path, lines=args.lines, level=args.level, minutes=args.minutes)
   await vt.get_overview(service.url, minutes=args.minutes)
   ```
   `visign_tools.py` chỉ cần stdlib và `httpx`, không import gì từ `backend/`, nên chép sang được.
3. Thêm vào system prompt một câu về `stage_origin_hint` (khóa này thay cho `slow_origin_hint` của bản web).
4. Chạy ViSign ở cổng 8100 (`$env:LIVE_PORT = 8100; python -m backend.live`), ObservantAI ở 8000, cùng một máy,
   ngoài Docker.

Test: `tests/test_observant_ai.py` (dùng bản chụp thật `docs/gd5/dashboard_fake_camera.json`) và hai test `/health`
trong `tests/test_live.py`.
