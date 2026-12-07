# Ghi chú cho GĐ4: MediaPipe trên trình duyệt

Người dùng quyết định ngày 06/12/2026.

**Kết quả bài so khớp (07/12/2026): cả hai bản web KHÔNG ĐẠT đủ ngưỡng, và không nhanh hơn Python trên máy dev.** Theo quy tắc ở mục 2, người dùng đồng ý chuyển sang MediaPipe ở backend Python cục bộ (07/12). Ghi chú này giữ nguyên làm lịch sử; kết quả GĐ4: [gd4/README.md](gd4/README.md).

## 1. Quyết định
- **MediaPipe chạy trên trình duyệt** (`@mediapipe/tasks-vision`, `HolisticLandmarker`, chế độ VIDEO, dùng GPU
  nếu có). Trình duyệt chỉ gửi **keypoint** qua WebSocket về backend cục bộ; khung hình không rời trình duyệt.
- Lý do: trên máy dev, MediaPipe Python chỉ dùng CPU và mất 26–103 ms/frame tùy chế độ điện năng
  (`docs/gd2/README.md` §4). Ở mức chậm chỉ còn khoảng 10 FPS.
- **Điều kiện:** phải qua bài kiểm tra so khớp ở mục 2 *trước khi* làm giao diện. Không qua thì chuyển sang
  MediaPipe ở backend Python và báo người dùng.

## 2. Bài kiểm tra so khớp web và Python (làm đầu tiên ở GĐ4)

**Dữ liệu:** 10 video tham chiếu QIPEDC (công khai). Chọn sao cho có đủ các loại:
- động tác hai tay;
- tay chạm hoặc che mặt;
- tay ra khỏi khung hình hoặc bị khuất;
- video 23.98 fps (`bố`).

Mẫu tự quay chỉ lưu keypoint, không có video, nên không dùng được cho bài này.

**Cách chạy:**
- Mỗi video được đưa qua cả hai bản, **cùng từng frame và cùng mốc thời gian (ms)**.
  - Bản Python: `data_collection.extractor.HolisticExtractor`.
  - Bản web: trang kiểm thử chạy headless (Playwright + Chromium). Trang đọc video, gọi `detectForVideo(frame, ts)`, rồi xuất keypoint theo đúng layout raw 1605 chiều.
- Cả hai dùng **cùng file model `.task`**, và ghi lại phiên bản npm cùng phiên bản pip.

**So sánh 1: keypoint sau chuẩn hóa** (`normalize_raw_sequence`, đơn vị là bề rộng vai):

| chỉ số | cách đo | ngưỡng đạt |
|---|---|---|
| sai số trung bình từng điểm | theo từng khối pose/mặt/tay trái/tay phải, chỉ ở frame cả hai bản đều có khối đó | ≤ 0.02 (gấp đôi nhiễu tăng cường 0.01) |
| sai số p95 từng điểm | như trên | ≤ 0.05 |
| thứ tự điểm | tương quan theo từng chỉ số điểm. Lệch thứ tự thì sai số tập trung ở vài chỉ số (ví dụ mặt 478 điểm chưa cắt về 468) | không chỉ số nào có sai số > 5× trung vị |
| trái/phải | tay trái của bản web có khớp tay trái của bản Python không (không đảo, không lật gương) | 100% frame |
| tay bị khuất | tỷ lệ frame mà một bản thấy tay còn bản kia không | ≤ 5% số frame |
| khối bị thiếu | bản web trả mảng rỗng thì phải thành `None` rồi khối 0 khi ghép, giống `_to_array` + `join_raw` | đúng 100% |

**So sánh 2: gloss do mô hình dự đoán**
- Cho cả hai chuỗi keypoint qua cùng gói mô hình.
- Đo tỷ lệ cửa sổ có cùng argmax: cần ≥ 95%.
- Đo chuỗi gloss do `OnlineRecognizer` phát ra: phải giống hệt ở ≥ 9/10 video.

**Lỗi dễ gặp, sửa được bằng chuẩn hóa hoặc xử lý trước:**
- **Lật gương:** chỉ lật ảnh *hiển thị* bằng CSS, còn khung hình đưa vào MediaPipe phải giữ nguyên, giống `record.py`.
- **Số điểm mặt:** bản web trả 478 điểm, phải cắt còn 468.
- **Pose:** bản web trả 33 điểm, phải cắt còn 25.
- **Tọa độ:** tọa độ chuẩn hóa theo kích thước video gốc, không theo canvas hiển thị. Tỷ lệ khung (aspect) gửi kèm theo luồng.
- **Mốc thời gian:** phải tăng dần, tính bằng ms theo `performance.now()`.

**Kết luận:**
- Đạt tất cả ngưỡng: làm giao diện với MediaPipe trên trình duyệt.
- Lệch đáng kể mà không sửa được bằng các cách trên: chuyển sang chạy MediaPipe ở backend Python
  (trình duyệt gửi frame JPEG qua WebSocket tới backend **cục bộ**) và **báo người dùng** trước khi làm tiếp.
- Kết quả ghi vào `docs/gd4/parity.md`.

## 3. FPS thực tế (đưa lên dashboard ở GĐ5)
Đo và lưu số liệu theo thời gian cho cả hai cách, kể cả cách không được chọn (đo trong bài so khớp):

| chỉ số | trình duyệt | backend Python |
|---|---|---|
| FPS camera | ✓ | ✓ |
| FPS keypoint (frame xử lý xong mỗi giây) | ✓ | ✓ |
| thời gian MediaPipe mỗi frame (p50/p95) | ✓ | ✓ |
| FPS keypoint mà backend nhận được | ✓ | — |

Backend cũng ghi FPS trung bình trong mỗi cửa sổ 2.67 s. FPS thấp kéo dài là một tín hiệu cảnh báo ở GĐ5.

## 4. Nhắc thêm từ GĐ2
- Backend gọi `configure_inference_threads()` khi khởi động.
- Tham số cửa sổ trượt đọc từ `bundle.json` (`stream`). Không hard-code.
