# GĐ4: FPS thực tế của pipeline live (đầu-cuối)

Sinh tự động bởi `python -m tools.live_e2e`. Chrome headless, camera giả 1280x720@30 (Chrome fake camera) phát lại video QIPEDC (chúng tôi + đi học / bạn + hiểu / mẹ + sức khỏe / tạm biệt, nghỉ 2 s giữa các câu), 45 s; frame gửi 1280×720 JPEG q70, tối đa 15 FPS; LLM mock. Bỏ 5 s đầu.

| chỉ số | TB | min | max |
|---|---|---|---|
| FPS camera | 29.0 | 24.4 | 30.1 |
| FPS trình duyệt gửi | 11.6 | 10.1 | 12.9 |
| FPS backend xử lý | 10.2 | 4.6 | 12.9 |
| MediaPipe p50 ms | 71.4 | 37.2 | 192.7 |
| MediaPipe p95 ms | 125.5 | 69.2 | 192.7 |
| nén JPEG ở trình duyệt (p50) ms | 19.3 | 13.5 | 27.4 |

Thời gian từng bước ở backend (200 frame gần nhất lúc kết thúc, ms):

| bước | p50 | p95 |
|---|---|---|
| chờ trong ô (độ dài 1) | 0.1 | 20.74 |
| giải mã JPEG | 4.2 | 10.44 |
| MediaPipe Holistic | 37.18 | 69.17 |
| cổng xác thực keypoint | 0.28 | 0.57 |
| chuẩn hóa + nội suy cửa sổ 80 frame (chỉ frame có suy luận) | 2.38 | 6.8 |
| mô hình nhận dạng (chỉ frame có suy luận) | 4.89 | 12.22 |
| chờ trong hàng gửi WebSocket | 0.24 | 0.59 |
| gửi WebSocket (tin keypoints) | 0.31 | 0.66 |
| backend nhận frame -> gửi xong tin keypoints | 47.51 | 97.39 |

Frame: backend nhận 402, xử lý 338, bỏ ở backend 64, bỏ ở trình duyệt 278; keypoint bị cổng xác thực loại 0/338.

## Câu nhận được

| gloss | câu | nguồn |
|---|---|---|
| bạn hiểu | Bạn hiểu. | llm |
| mẹ sức khỏe | Mẹ sức khỏe. | llm |
| tạm biệt | Tạm biệt | single |
| chúng tôi đi học | Chúng tôi đi học. | llm |

Mô hình bootstrap đã học chính các video này, nên câu đúng ở đây chỉ chứng tỏ pipeline chạy thông, không phải độ chính xác thật. **Chưa test với webcam thật**: hướng dẫn tự chạy ở [webcam.md](webcam.md).
