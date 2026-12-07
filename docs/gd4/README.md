# GĐ4 bước 1: kết quả so khớp MediaPipe web và Python (07/12/2026)

Chi tiết sinh tự động: [parity_1280x720.md](parity_1280x720.md), [parity_640x360.md](parity_640x360.md)
(chạy lại bằng `python -m tools.mediapipe_parity [--scale 0.5]`). Cách làm và ngưỡng đặt **trước** khi chạy:
[docs/gd4_notes.md](../gd4_notes.md) §2.

## Cách làm
- **Dữ liệu:** 10 video QIPEDC (1066 frame), gồm:
  - động tác hai tay;
  - tay chạm mặt;
  - tay ra khỏi khung;
  - video 23.98 fps.
- **Cùng đầu vào:**
  - Cùng frame: crc32 lệch 0 frame.
  - Cùng mốc thời gian.
  - Cùng file `holistic_landmarker.task`.
  - Cùng phiên bản: MediaPipe Python 1.3.0 và npm `@mediapipe/tasks-vision` 1.3.0.
- **Môi trường bản web:** Chrome 158 headless, GPU thật (Intel Iris Xe, ANGLE D3D11).
- **Đường đi dữ liệu:** bản web dùng đúng đường dữ liệu sẽ dùng thật: `keypoints.js` → `KeypointMessage` → `join_raw`.
- **Hai độ phân giải:** 1280×720 (gốc) và 640×360 (gần webcam).

## Kết quả (640×360; 1280×720 tương tự)

| tiêu chí | ngưỡng | web CPU (WASM) | web GPU (WebGL) |
|---|---|---|---|
| sai số TB từng điểm, khối xấu nhất | ≤ 0.02 | 0.008 ✅ | 0.046 ❌ (pose z; mặt lệch đều 0.016) |
| sai số p95, khối xấu nhất | ≤ 0.05 | 0.12 ❌ (tay) | 0.18 ❌ |
| thứ tự điểm (max/trung vị) | ≤ 5 | 7.95 ❌ * | 3.28 ✅ |
| trái/phải khớp | 100% | 100% ✅ | 100% ✅ |
| tay bị khuất lệch | ≤ 5% | 1.3% ✅ | 5.8% ❌ |
| khối thiếu → null → 0; pose 33→25, mặt 478→468 | 100% | 100% ✅ | 100% ✅ |
| cùng argmax từng cửa sổ (LSTM / Transformer) | ≥ 95% | 100% / 100% ✅ | 99.2% / 99.2% ✅ |
| chuỗi gloss phát ra giống hệt | ≥ 9/10 | 10/10 ✅ | 10/10 ✅ (1280×720: Transformer 9/10) |
| **thời gian MediaPipe mỗi frame p50** | — | **236 ms (≈ 4.5 FPS)** | **117 ms (≈ 7.7 FPS)** |
| *(so sánh: Python CPU)* | — | *97 ms (≈ 10 FPS)* | |

\* Tiêu chí "thứ tự điểm" vượt ngưỡng ở các điểm ngón tay trên pose (chỉ số 17–22, thường ở ngoài khung).
Sai số tuyệt đối của chúng chỉ 0.0003–0.0007; trung vị quá nhỏ nên tỷ lệ bị phóng lên.
Thứ tự điểm **không** bị đảo: mặt lệch 0.0002, pose x,y lệch 0.0004.

## Nhận xét
1. **Web CPU gần như trùng Python.**
   - Mặt lệch 0.0002, pose lệch 0.0004 (x,y).
   - Các video tạm biệt, sức khỏe, hiểu, bốn, đi lệch dưới 0.002.
   - Phần lệch tập trung ở tay của 3–4 video (chúng tôi, chị, ông bà).
     - Ở chế độ VIDEO, MediaPipe bám tay theo frame trước. Một khác biệt số học nhỏ lúc tay mới xuất hiện có thể kéo theo vài frame lệch.
     - Đa số frame lệch (11/14) nằm trong ±3 frame quanh lúc tay xuất hiện hoặc biến mất.
   - Gloss do mô hình dự đoán không đổi.
2. **Web GPU lệch có hệ thống.** Đây là khác biệt tính toán trên GPU, không phải lỗi bố cục, nên không chuẩn hóa được:
   - mặt lệch đều khoảng 0.016;
   - z của pose lệch lớn;
   - tay khuất lệch 6–7%.
3. **Bản web không nhanh hơn trên máy này.**
   - Web CPU chỉ khoảng 4.5 FPS; web GPU khoảng 7.7 FPS; Python khoảng 10 FPS.
   - Lý do chọn trình duyệt ở `gd4_notes.md` là tốc độ, nên lý do này không còn đứng vững.
   - Lưu ý: đo headless, và mỗi frame phải tải ImageData lên GPU. Với camera thật, bản web GPU có thể nhanh hơn một chút, nhưng khó vượt xa Python.
4. **Mô hình đã thuộc lòng 30 video này (bootstrap).** Vì vậy phần so gloss chỉ cho thấy khác biệt keypoint chưa đủ đổi quyết định trên dữ liệu đã học. Chưa nói được gì cho người ký mới.

## Kết luận theo quy tắc đã đặt trước
- **Cả hai bản web đều KHÔNG ĐẠT đủ ngưỡng.**
  - Web CPU trượt p95 ở tay. Đây là lệch do bám tay, không sửa được bằng chuẩn hóa.
  - Web GPU trượt cả sai số trung bình lẫn tay khuất.
- **Theo quyết định ngày 06/12:** chuyển sang chạy **MediaPipe ở backend Python cục bộ**.
  - Trình duyệt gửi frame JPEG qua WebSocket tới `127.0.0.1`. Frame không rời máy, không lưu xuống đĩa.
  - Ưu điểm thêm: keypoint lúc chạy thật đến từ **đúng bản MediaPipe đã dùng để trích dữ liệu huấn luyện**, nên không có lệch phân phối giữa huấn luyện và suy luận.
- **Chờ người dùng xác nhận trước khi làm giao diện.**

## Số liệu FPS cho dashboard GĐ5
Lấy từ `parity_*.json`, mục `timing`. Ở GĐ4, FPS camera thật và FPS keypoint được đo trực tiếp trong ứng dụng.
