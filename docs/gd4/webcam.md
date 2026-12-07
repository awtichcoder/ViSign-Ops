# GĐ4: tự chạy thử với webcam thật

Mọi số đo ở GĐ4 đến từ video QIPEDC và **camera giả** của Chrome (phát lại file video). **Chưa test với webcam
thật.** Hướng dẫn này để bạn tự chạy và gửi lại số liệu.

## 1. Khởi động (PowerShell, ở thư mục gốc repo)

```powershell
.venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt                  # lần đầu
cd frontend; npm install; npm run build; cd ..           # lần đầu, hoặc sau khi kéo code mới
python -m backend.live
```

Mở **http://127.0.0.1:8000** bằng Chrome hoặc Edge, bấm **Bật camera**, cho phép quyền camera.

- Máy chủ chỉ nghe trên 127.0.0.1. Đừng mở trang bằng IP LAN hay qua máy khác: frame camera chỉ an toàn khi
  trình duyệt và backend chạy trên cùng một máy.
- LLM lấy theo `.env` (`MOCK_LLM`). Huy hiệu góc phải cho biết đang ở **MOCK** hay LLM thật.
- Mặc định gửi 1280×720 JPEG 70 (docs/gd4/README.md §4). Muốn thử cấu hình khác, đặt trong `.env` rồi chạy lại,
  ví dụ `LIVE_JPEG_QUALITY=90` hoặc `LIVE_WIDTH=640`, `LIVE_HEIGHT=360`, `LIVE_MAX_FPS=15`.

## 2. Thử gì (khoảng 5 phút)

| bước | làm gì | mong đợi |
|---|---|---|
| a | Ngồi yên 10 s, tay để dưới | không có gloss nào |
| b | Đứng sao cho thấy đầu, vai, hai tay; ánh sáng phía trước mặt | khung xương vẽ khớp với tay |
| c | Ký từng câu, dừng tay 2 s giữa hai câu: *chúng tôi + đi học*, *bạn + hiểu*, *mẹ + sức khỏe*, *tạm biệt* | gloss hiện lần lượt, câu tự kết thúc sau khi dừng 1,5 s |
| d | Ký một câu rồi bấm **Enter** ngay | câu kết thúc bằng nút |
| e | Cử động tay bất kỳ, không ký (gãi đầu, chỉnh tóc) 10 s | ít hoặc không có gloss |
| f | Đưa một tay ra khỏi khung, rồi đưa lại | không lỗi, khung xương mất rồi hiện lại |

Mô hình hiện chỉ học từ video QIPEDC (bootstrap), chưa có người ký thật, nên **nhận sai là bình thường**. Lần
này cần xem pipeline có chạy ổn định không và FPS thật bao nhiêu, chưa phải độ chính xác.

## 3. Quan sát gì trên giao diện

- **Thanh số liệu** (cuối trang): FPS camera, FPS gửi, **FPS xử lý** (backend), MediaPipe p50, frame bỏ ở backend
  và trình duyệt, % keypoint bị loại.
- **Thời gian từng bước** (bấm để mở, dưới thanh số liệu): nén JPEG ở trình duyệt, chờ, giải mã, MediaPipe, xác
  thực, chuẩn hóa, mô hình, gửi WebSocket, tổng ở backend.
- Khung xương có trễ rõ so với tay thật không (ước lượng bằng mắt: dưới 0,2 s hay hơn)?
- Máy có nóng, quạt có quay mạnh không? Có đang cắm sạc không? Chế độ điện năng/hiệu năng (Windows, MyASUS) là gì?
  Trên máy dev, MediaPipe lúc ~30 ms, lúc ~95 ms/frame mà chưa rõ vì sao (docs/gd4/README.md §6). Nếu MediaPipe
  p50 quanh 90 ms, thử chuyển sang chế độ hiệu năng cao rồi chạy lại.

## 4. Gửi lại cho mình

Sau khi tắt camera (hoặc tắt máy chủ bằng Ctrl+C), chạy:

```powershell
python -m tools.live_report --out logs\webcam_report.md
```

Gửi lại **nội dung `logs\webcam_report.md`** (dán vào chat), kèm vài dòng:
- webcam gì, độ phân giải (thanh số liệu hiện cỡ frame gửi đi), có cắm sạc không;
- bước nào ở mục 2 không như mong đợi;
- (nếu được) ảnh chụp thanh số liệu và bảng thời gian từng bước.

Bản tóm tắt chỉ có số liệu (FPS, số frame, thời gian từng bước, nguồn ghép câu). Trace
`logs/live_trace.jsonl` không có frame, keypoint, gloss hay câu tiếng Việt. Không gửi video hay ảnh có mặt
bạn nếu không muốn; ảnh chụp thanh số liệu là đủ.
