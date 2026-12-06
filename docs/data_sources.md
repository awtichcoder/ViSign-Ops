# Nguồn dữ liệu và định dạng keypoint

## 1. Các nguồn

| Nguồn | Nội dung | Giấy phép | Vai trò trong đồ án |
|---|---|---|---|
| **VOYA_VSL**: [Kateht/VOYA_VSL](https://huggingface.co/datasets/Kateht/VOYA_VSL) | Keypoint MediaPipe, 161 lớp (`class_0001..0161`), mỗi lớp 1001 chuỗi `(60, 1605)`, ~350 MB/lớp (~56 GB tổng) | MIT | Thử nhanh pipeline và kiến trúc mô hình; có thể tiền huấn luyện. **Không có lớp nào trùng 30 từ mục tiêu** (161 lớp đầu là địa danh, tên nước, cảm xúc…) |
| **QIPEDC**: [qipedc.moet.gov.vn](https://qipedc.moet.gov.vn) | Từ điển ngôn ngữ ký hiệu Việt Nam ("Video 4000 từ", dự án QIPEDC của Bộ GD&ĐT): 4362 video, mã `D…`/`W…`, hậu tố B/N/T = biến thể Bắc/Nam/Trung | theo trang nguồn (chỉ dùng tra cứu, không phân phối lại video) | **Video tham chiếu chính thức**: mỗi gloss một video miền Nam để người tham gia ký đúng chuẩn; keypoint trích từ đó dùng làm tập test "người lạ" |
| **SignConnect**: [Lakeserl/SignConnect](https://huggingface.co/datasets/Lakeserl/SignConnect) | Bản sao 4362 video QIPEDC trên Hugging Face, cùng tên file | MIT | Nguồn dự phòng khi QIPEDC không phản hồi (`download_references` tự chuyển) |
| **Tự quay** | 30 từ × 30–50 mẫu × 3–5 người, 30 frame/mẫu | dữ liệu riêng, có phiếu đồng ý | **Nguồn huấn luyện chính** |

Trích dẫn VOYA_VSL (theo trang dataset):
```
@misc{voya_vsl_2025,
  author = {Kateht et al.}, title = {VOYA Vietnamese Sign Language Dataset},
  year = {2025}, publisher = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/Kateht/VOYA_VSL}}
}
```
QIPEDC: Dự án Nâng cao chất lượng giáo dục cho người khuyết tật (QIPEDC), Bộ Giáo dục và Đào tạo,
*Từ điển ngôn ngữ ký hiệu Việt Nam*, https://qipedc.moet.gov.vn/dictionary (truy cập 06/12/2026).
SignConnect: Lakeserl, *SignConnect: Vietnamese Sign Language Dataset* (Hugging Face, 2025).
Ghi cả ba nguồn trong mục tài liệu tham khảo của báo cáo.

## 2. Từ điển 30 từ (biến thể miền Nam)

Chính sách: **một biến thể duy nhất, miền Nam (TP.HCM)** cho toàn bộ dữ liệu.
- Mã QIPEDC có hậu tố `N`: lấy đúng video miền Nam (`region = "nam"`), 9 từ.
- Mã không hậu tố: QIPEDC chỉ có **một video và không ghi vùng miền** (`region = "khong_ghi"`), 21 từ.
  Người tham gia ký theo video đó; nếu người ký miền Nam thấy cách ký địa phương khác, ghi chú lại
  chứ không tự đổi động tác.
- Mã `B`/`T` bị `QipedcRef` (backend/vocab.py) **từ chối khi nạp từ điển**, nên không thể lỡ dùng.
- Kiểm chứng hậu tố: nhãn VOYA_VSL ghi "(bắc)/(nam)/(trung)" theo đúng thứ tự `D0001B/N/T`.
- `download_references` đối chiếu `qipedc.word` với danh mục trực tuyến của QIPEDC
  (API `/dictionary/getAll`) mỗi lần tải; lệch là báo lỗi.

### Thay 8 từ không có video tham chiếu (06/12/2026)
8 từ ban đầu (cảm ơn, tôi, anh, em, ăn, uống, học, ngày mai) **không có mục riêng trên QIPEDC**.
VOYA_VSL chỉ có 161 lớp tải được (địa danh, ngày lễ, món ăn…), không có từ thông dụng phù hợp.
Cách chọn từ thay thế, không đoán động tác:
1. Lọc khoảng 30 ứng viên thông dụng trên QIPEDC có biến thể `N` hoặc chỉ có một video.
2. Tải video, trích keypoint, đo DTW chuyển động tay giữa từng cặp (`data_collection/compare_signs.py`).
3. Loại ứng viên quá giống từ đã có. Ví dụ: cơm ↔ bố 0.69, con trai ↔ hiểu 0.84, muốn ↔ hiểu 0.89,
   đợi ↔ hai 0.81, bố mẹ ↔ bố 0.92, học tập ↔ đi học 0.77.
4. Loại động tác ghép quá dài so với cửa sổ 30 frame. Ví dụ: ăn uống kéo dài 188 frame ≈ 6 giây.

| Từ cũ | Từ mới | Mã QIPEDC | DTW tới từ gần nhất | Lý do |
|---|---|---|---|---|
| cảm ơn | vui mừng | W03889N | 2.45 (sức khỏe) | cảm xúc khi chào hỏi, rất khác biệt |
| tôi | chúng tôi | D0134 | 1.85 (chị) | đại từ ngôi thứ nhất duy nhất có trên QIPEDC |
| anh | ông bà | D0151N | 1.68 (không) | gia đình, có biến thể Nam |
| em | em gái | W01350 | 1.49 (không) | "em trai" bị loại vì gần "hiểu" (1.08) |
| ăn | đồ ăn | D0444 | 1.17 (đồ uống) | "ăn uống" bị loại vì quá dài |
| uống | đồ uống | D0443 | 1.17 (đồ ăn) | giữ cặp ăn/uống cho câu thường ngày; là cặp mới gần nhau nhất, cần theo dõi |
| học | đọc sách | W01239 | 2.55 (sức khỏe) | "đi học" bị loại vì gần "chào" (1.16) và gần "đi" về ngữ nghĩa |
| ngày mai | tháng | W03167N | 2.99 (chị) | ghép được với số ("ba tháng") |

Ngoài ra, gloss "khỏe" đổi thành **"sức khỏe"** cho đúng mục QIPEDC W03043.
"mẹ" giữ gloss "mẹ", vì mục QIPEDC W02110 là "má (giống: mẹ)".

Bảng DTW đầy đủ của 30 từ nằm ở [sign_similarity.md](sign_similarity.md).
Trung vị là 2.81. Các cặp gần nhau nhất **đều là số đếm** (0.66–0.89), vì chúng chỉ khác nhau
ở hình dạng bàn tay. Ở GĐ2 mô hình cần đặc trưng hình dạng tay đủ tốt, và cần theo dõi
riêng ma trận nhầm lẫn của nhóm số đếm.

## 3. Định dạng lưu trữ RAW `voya1605` (trùng VOYA_VSL)

Mỗi frame là 1605 số float32, toạ độ ảnh thô của MediaPipe (x, y ∈ [0, 1]); phần không
phát hiện được điền 0. Đã kiểm chứng trên `class_0001.npz` (vai = pose 11/12 ở cột 33–38).

| Cột | Nội dung | Số giá trị |
|---|---|---|
| 0–74 | Pose 25 điểm thân trên (MediaPipe 0..24) × (x, y, z) | 75 |
| 75–1478 | Face mesh 468 điểm × (x, y, z) | 1404 |
| 1479–1541 | Tay trái (của người ký) 21 điểm × (x, y, z) | 63 |
| 1542–1604 | Tay phải 21 điểm × (x, y, z) | 63 |

Lý do lưu dạng thô, tương thích VOYA:
- Dùng chung **một** hàm chuẩn hóa cho VOYA, video QIPEDC, dữ liệu tự quay và luồng live.
- Đổi cách chuẩn hóa hoặc tập điểm mặt sau này không cần quay lại.

## 4. Định dạng đặc trưng `FEATURE` 294 chiều (KeypointFrame / mô hình)

`backend/keypoints/normalize.py`:
1. Sửa tỷ lệ khung hình: x, z × (W/H).
2. Gốc = trung điểm 2 vai, đơn vị = độ rộng vai. Khi vai suy biến (quay nghiêng):
   đơn vị = 2 × khoảng cách mũi → trung điểm vai. Vẫn suy biến thì loại frame (`invalid_scale`).
3. Pose 25 điểm (75), mặt rút gọn 31 điểm (93: lông mày, mắt, môi, mũi, viền mặt),
   2 tay (63 + 63). Tay hoặc mặt thiếu thì điền 0 trong vector, là `None` trong KeypointFrame.
4. Mọi giá trị phải hữu hạn và |v| ≤ 10 độ rộng vai.

## 5. Lưu ý cho GĐ2
- Video QIPEDC có đoạn nghỉ ở đầu và cuối (tay buông, ngoài khung), chỉ khoảng 35–100% frame có tay.
  Cần cắt đoạn có tay trước khi lấy cửa sổ 30 frame.
- QIPEDC quay ở ~30 FPS, người ký mẫu ký chậm: đoạn có tay dài 35–128 frame (trung vị ~52),
  dài hơn cửa sổ 30 frame. GĐ2 cần lấy mẫu lại theo thời gian khi dùng làm tập test.
- QIPEDC quay ở ~30 FPS. Dữ liệu tự quay có FPS thực tế ghi trong metadata (`fps`, `timestamps_ms`).
  Lấy mẫu lại theo thời gian nếu FPS lệch nhiều.
- VOYA không ghi tỷ lệ khung hình, nên khi chuẩn hóa cần giả định aspect (sẽ ước lượng ở GĐ2).
