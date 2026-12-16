# nhat-ki.md: nhật ký kỹ thuật

Ghi lại lịch sử làm việc để sau này biết vì sao có thay đổi nào đó.

Quy tắc:
- Mỗi session thêm **một mục mới ở cuối file**. Chỉ thêm, không sửa hoặc xóa các mục cũ.
- Ghi quyết định và lý do, không chỉ ghi việc đã làm.

Mẫu:

```
## [Ngày giờ] - [Tên người làm] - [Nhánh]
- Việc đã làm:
- Quyết định kỹ thuật và lý do:
- Vấn đề gặp phải và cách xử lý:
- Commit liên quan:
```

---

## 2026-12-16 18:50 (UTC+7) - Claude (cho kiệt) - kiet
- Việc đã làm:
  - Tạo nhánh `kiet` từ `main` (commit `587c80b`), vì remote chỉ có `main`, chưa có nhánh riêng của ai.
  - Thêm `handoff.md` (trạng thái hiện tại, danh sách file, bước tiếp theo) và `nhat-ki.md` (file này).
  - Thêm vào `README.md` một mục ngắn trỏ tới hai file.
- Quyết định kỹ thuật và lý do:
  - Đặt hai file ở thư mục gốc repo để người hoặc AI mở repo thấy ngay, và để lượt chạy tự động đọc được mà không phải tìm.
  - "Bước tiếp theo" chỉ gồm việc làm được khi **không có** LLM thật, webcam hay dữ liệu mới (pytest, `--check`, `--plan`,
    chạy mock), vì phiên tự động không có `.env` và không có camera. Các việc cần người dùng được tách riêng thành danh sách
    "Đang chờ người dùng" để phiên sau không cố làm.
  - Không đổi code trong session này.
- Vấn đề gặp phải và cách xử lý:
  - Chưa chạy `python -m pytest` trong session này (môi trường chưa cài thư viện của dự án); đưa thành bước 1 của phiên sau.
- Commit liên quan: `741670d` (thêm handoff.md, nhat-ki.md, mục README), đã push lên `origin/kiet`, không conflict với `main`.
