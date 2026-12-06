# PHIẾU ĐỒNG Ý THAM GIA THU THẬP DỮ LIỆU (phiên bản 1.0)

**Đề tài:** Hệ thống dịch ngôn ngữ ký hiệu tiếng Việt thời gian thực qua webcam
**Đơn vị thực hiện:** ……………………………… **Người phụ trách:** ………………………………

## 1. Mục đích
Thu thập chuyển động tay, thân và một số điểm trên khuôn mặt khi bạn thực hiện khoảng
30 từ ký hiệu, để huấn luyện và đánh giá mô hình nhận dạng trong đồ án sinh viên.

## 2. Dữ liệu được lưu
- **Chỉ lưu toạ độ các điểm khung xương** (keypoint) do MediaPipe trích xuất.
  **Không lưu video, không lưu ảnh** khuôn mặt của bạn.
- Dữ liệu gắn với **mã giả danh** (ví dụ S03), không gắn với họ tên.
  Bảng đối chiếu mã ↔ họ tên chỉ nằm trên phiếu giấy này, do người phụ trách giữ.
- Thời gian quay dự kiến: 30–60 phút, có nghỉ giữa các lượt.

## 3. Sử dụng và chia sẻ
- Dữ liệu chỉ dùng cho đồ án này: huấn luyện, đánh giá, báo cáo kết quả tổng hợp.
- Không gửi dữ liệu keypoint ra dịch vụ bên ngoài (chỉ chuỗi từ dạng văn bản được gửi
  đến mô hình ngôn ngữ để ghép câu, không kèm thông tin về bạn).
- Hình minh hoạ trong báo cáo (nếu có) chỉ là khung xương, không phải ảnh thật.
- Dữ liệu sẽ bị xoá sau khi kết thúc đồ án (dự kiến: ……/……/……), trừ khi bạn đồng ý
  ở mục 5.

## 4. Quyền của bạn
- Tham gia là **tự nguyện**. Bạn có thể dừng bất kỳ lúc nào mà không cần nêu lý do.
- Bạn có thể **rút lại đồng ý** sau buổi quay: toàn bộ mẫu gắn với mã của bạn sẽ bị xoá
  (`python -m data_collection.consent withdraw --signer <mã>`).
- Liên hệ: ……………………………… (email/điện thoại).

## 5. Lựa chọn thêm (đánh dấu nếu đồng ý)
- [ ] Cho phép giữ dữ liệu keypoint (ẩn danh) sau khi kết thúc đồ án cho nghiên cứu tiếp theo.

## 6. Xác nhận
Tôi đã đọc, hiểu nội dung trên và đồng ý tham gia.

| | Người tham gia | Người phụ trách |
|---|---|---|
| Họ tên | | |
| Mã giả danh | S…… | |
| Tay thuận | ☐ phải ☐ trái | |
| Chữ ký | | |
| Ngày | | |
