# GĐ5: kịch bản bơm lỗi và thời gian phát hiện cảnh báo

Sinh tự động bởi `python -m tools.alert_drills --repeat 3`. Máy chủ live thật (127.0.0.1), camera giả 15 FPS qua WebSocket, MediaPipe giả, mô hình giả theo kịch bản, LLM mock. Chạy bình thường 8 s rồi bơm lỗi; thời gian phát hiện = lúc cảnh báo bật - lúc bơm lỗi (riêng `daily_tokens`: - lúc tổng token vượt ngưỡng). Trace gửi tới Phoenix (project `visign-drills`).

| quy tắc | ngưỡng | lỗi bơm vào | bật | thời gian phát hiện (s) | giá trị lúc bật | cảnh báo kéo theo |
|---|---|---|---|---|---|---|
| `e2e_frame_latency` | 1500.0 | MediaPipe giả chậm 1,6 s/frame | 3/3 | 6.52 (min 6.50, max 6.53) | 1616.579 p95 1617 ms trên 57 mẫu | frame_drop_rate |
| `e2e_client_latency` | 1500.0 | mạng trình duyệt -> backend trễ 1,6 s | 3/3 | 2.34 (min 2.20, max 3.12) | 1711.8 p95 1712 ms trên 9 mẫu | – |
| `e2e_sentence_latency` | 1500.0 | LLM mock trả lời sau 1,6 s | 3/3 | 3.53 (min 3.45, max 3.72) | 1603.01 max 1603 ms trên 3 mẫu | – |
| `mediapipe_slow` | 60.0 | MediaPipe giả 80 ms/frame | 3/3 | 6.16 (min 6.09, max 6.26) | 80.313 p50 80 ms trên 120 mẫu | – |
| `frame_drop_rate` | 0.3 | camera giả gửi 60 FPS (bỏ giới hạn max_fps) | 3/3 | 4.19 (min 4.14, max 4.36) | 0.301 75/249 | – |
| `validation_error_repeat` | n=3 | LLM mock luôn trả JSON hỏng (bad_json) | 3/3 | 2.09 (min 2.05, max 2.20) | 4.0 json_invalid ×4 | retry_rate |
| `retry_rate` | 0.5 | LLM mock sai lần đầu, đúng lần 2 (bad_json,ok) | 3/3 | 7.38 (min 7.33, max 7.38) | 0.6 TB 0.60 trên 5 câu | – |
| `fallback_streak` | n=3 | LLM mock lỗi HTTP 500 (api_error) | 3/3 | 7.26 (min 7.20, max 7.36) | 3.0 3 câu liên tiếp | – |
| `gloss_repeat` | n=4 | mô hình giả kẹt ở một gloss | 3/3 | 2.55 (min 2.45, max 2.58) | 5.0 «bạn» ×5 trong 10 s | – |
| `daily_tokens` | 200000 | ngưỡng = token đã dùng + 1500; câu bình thường tiếp tục | 3/3 | 0.00 (min 0.00, max 0.00) | 2208.0 2208 token hôm nay | – |

Báo động giả trong lúc chạy bình thường (trước khi bơm lỗi): **không có**.

Thời gian phát hiện gồm: thời gian để lỗi biểu hiện thành số liệu (ví dụ 1 frame chậm 1,6 s), số mẫu tối thiểu của quy tắc (min_samples), nhịp đánh giá (quy tắc theo frame tối đa 4 lần/giây, mọi quy tắc mỗi giây theo nhịp `tick`) và, với quy tắc theo câu, thời gian để có câu kế tiếp (camera giả bấm "kết thúc câu" sau mỗi 2 gloss, ~2 s/câu).
