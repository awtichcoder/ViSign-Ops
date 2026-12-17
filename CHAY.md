# Chạy ViSign trên máy này

Mở **PowerShell**, copy từng khối dưới đây, dán vào rồi nhấn Enter.

## 1. Vào thư mục dự án và bật môi trường Python

```powershell
cd C:\CNPM\AI-NgonNgu
.\.venv\Scripts\Activate.ps1
```

Nếu PowerShell báo lỗi "running scripts is disabled", chạy lệnh này một lần rồi chạy lại khối trên:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

## 2. Build giao diện (chỉ cần khi vừa kéo code mới về)

```powershell
cd frontend; npm install; npm run build; cd ..
```

## 3. Chạy chương trình

```powershell
python -m backend.live
```

Khi thấy dòng `ViSign live: http://127.0.0.1:8000`, mở trình duyệt:

- Giao diện: http://127.0.0.1:8000, bấm **"Bật camera"**
- Dashboard giám sát: http://127.0.0.1:8000/monitor.html

**Tắt:** quay lại cửa sổ PowerShell, nhấn `Ctrl + C`.

## Tùy chọn: xem trace bằng Phoenix

Mở thêm một cửa sổ PowerShell, làm lại bước 1, rồi chạy (trước bước 3):

```powershell
python -m tools.phoenix_local
```

Phoenix ở http://127.0.0.1:6006.

## Ghi chú

- `MOCK_LLM=true` trong `.env`: ghép câu bằng luật, không tốn token. Đặt `false` để dùng LLM thật.
- Máy chủ chỉ nghe trên 127.0.0.1, chỉ máy này truy cập được.
