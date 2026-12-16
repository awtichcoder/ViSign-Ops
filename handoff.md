# handoff.md: bàn giao giữa các phiên làm việc

Người hoặc AI mở phiên sau: đọc file này trước, rồi đọc mục cuối của [nhat-ki.md](nhat-ki.md).
File này chỉ giữ **trạng thái hiện tại**; lịch sử nằm ở `nhat-ki.md`.

## Trạng thái hiện tại

- **Nhánh đang làm:** `main`. Theo lời kiệt ngày 16/12/2026, việc làm đẩy thẳng lên `main` ("main lun").
  Nhánh `kiet` trên remote dừng ở `26dbad9`, cũ hơn `main`. Nhánh `khoa` chưa có trên remote.
- **Commit code mới nhất:** `b1c0bc5` trên `main` (17/12/2026): thí nghiệm B dừng sớm khi thiếu gói nhận dạng, trước khi gọi LLM.
- **Tiến độ dự án:** GĐ1–GĐ6 xong (phần LLM chạy bằng mock). GĐ7 (thí nghiệm A, B, C) có script và mẫu báo cáo,
  **chưa chạy với LLM thật**, chưa có kết quả.
- **Kiểm tra phiên 17/12/2026 (máy cloud, Python 3.13, venv cài đủ 3 file requirements, torch bản PyPI):**
  - `python -m pytest`: **289 test pass**, không test nào hỏng.
  - `experiments.gloss_sequences --check`: `khớp`.
  - `--plan`: A (864 / 2 376) và B (219 / 675 / 1 332) khớp bảng `docs/gd7/README.md` §6. C chạy ở chế độ mock in số của mock
    (canary 10%); tính lại với cấu hình LLM thật ra 5 561 / 17 567 lần gọi, 101 / 298 phút, hạn mức 8 342: khớp bảng.
  - `exp_a_retry --allow-mock --limit 5 --faults bad_json,reinterpret,ok`: chạy hết, file `_MOCK` bị `.gitignore` chặn.
  - `exp_b_tool_validation --allow-mock --limit 5`: phần gloss chạy hết. Phần keypoint cần gói mô hình
    `models/recognizer/lstm-voc3-bootstrap-20261207-1328/` và 30 video QIPEDC trong `data/`, cả hai không commit nên máy
    cloud không có. Đã sửa để lệnh báo lỗi rõ và dừng **trước** khi gọi LLM (commit `b1c0bc5`).
- **Đang chờ người dùng (phiên tự động không làm được):**
  - cấu hình endpoint LLM thật trong `.env` (`MOCK_LLM=false`) để chạy GĐ7 thật;
  - phần keypoint của thí nghiệm B và thí nghiệm C cần `models/` và `data/` (video QIPEDC) trên máy của kiệt;
  - chạy thử với webcam thật theo [docs/gd4/webcam.md](docs/gd4/webcam.md);
  - quay mẫu S01 (train/test) để thoát chế độ bootstrap của GĐ2;
  - bảng nhãn và link dữ liệu Multi-VSL từ nhóm tác giả ([docs/data_sources.md](docs/data_sources.md)).

## Danh sách file hiện tại

| file / thư mục | vai trò |
|---|---|
| `README.md` | tổng quan, bảng tiến độ GĐ1–GĐ7, lệnh chạy từng giai đoạn |
| `handoff.md`, `nhat-ki.md` | bàn giao giữa các phiên và nhật ký kỹ thuật (quy trình ở cuối file này) |
| `.env.example` | mẫu cấu hình; `.env` thật không commit |
| `pyproject.toml` | cấu hình pytest (`testpaths = tests`) và ruff (dòng 120) |
| `backend/schemas/` | schema Pydantic: `KeypointFrame`, `GlossPrediction`, `SignTranslation` |
| `backend/keypoints/` | bố cục, chuẩn hóa, cổng xác thực keypoint, cửa sổ 80 frame |
| `backend/recognition/` | đặc trưng, LSTM/Transformer, gói mô hình, nhận dạng trực tuyến, `GlossValidator` |
| `backend/llm/`, `backend/config.py` | `LLMClient`, backend OpenAI và mock, đọc `.env` |
| `backend/compose/` | prompt, cache, retry, fallback, gom câu |
| `backend/live/` | máy chủ FastAPI + WebSocket (chỉ 127.0.0.1) |
| `backend/observability/` | tracing OpenTelemetry, Monitor, cảnh báo (`resources/monitoring.toml`) |
| `backend/release/` | stable/canary, cổng phát hành, router theo phiên, rollback (`resources/releases.toml`) |
| `data_collection/` | quay webcam, trích keypoint, sổ đồng ý, Multi-VSL |
| `training/` | huấn luyện, đánh giá, kiểm tra chịu nhiễu, độ trễ |
| `tools/` | công cụ đo GĐ4–GĐ6 (parity, FPS, Phoenix, bơm lỗi, cổng phát hành, kịch bản canary) |
| `experiments/` | script thí nghiệm GĐ7 A/B/C, bộ chuỗi gloss cố định, `report.py` |
| `frontend/` | giao diện React (trang live, dashboard `/monitor.html`) |
| `tests/` | 16 file test pytest |
| `docs/gd2` … `docs/gd7` | kết quả và thiết kế từng giai đoạn; `docs/gd7/README.md` là kế hoạch thí nghiệm |

## File đã chỉnh sửa trong session này

- `experiments/exp_b_tool_validation.py`: kiểm tra gói nhận dạng có `bundle.json` trước phần gloss; thiếu thì in hướng dẫn
  (chép gói, `--bundle`, hoặc `--part gloss`) và trả mã 2.
- `tests/test_experiments.py`: thêm `test_exp_b_missing_bundle_stops_before_any_llm_call`.
- `handoff.md`, `nhat-ki.md`: cập nhật theo quy trình.

## Bước tiếp theo

Các việc chạy được trên máy cloud mà không cần LLM thật hay dữ liệu đã xong. Phần còn lại của GĐ7 cần kiệt.
Việc nhỏ còn làm được tự động, trên `main`:

1. **Sửa cú pháp cho Python 3.11.** `pyproject.toml` ghi `requires-python = ">=3.11"`, nhưng `tools/live_configs.py` dòng 206
   lồng f-string dùng lại dấu nháy, chỉ chạy được từ Python 3.12 (`ruff check` báo `invalid-syntax`). Tách biểu thức
   `jpeg_kb_mean` ra biến trước dòng đó; chạy lại `python -m pytest` và `ruff check tools/live_configs.py`.
2. **Dọn cảnh báo ruff an toàn.** `ruff check .` báo 177 cảnh báo (phần lớn là sắp xếp import). Chỉ sửa loại tự sửa an toàn
   (`ruff check --fix`, không `--unsafe-fixes`), chạy lại pytest. `F821` ở `backend/keypoints/validator.py` dòng 60, 64 là
   báo nhầm (lambda được gọi ngay trong khối `except`), không cần sửa.
3. Khi kiệt cấu hình endpoint thật và có `models/`, `data/` trên máy: `python -m backend.llm_ping`, rồi
   `python -m experiments.exp_a_retry --limit 5` theo `docs/gd7/README.md` §6, xem token thật trước khi chạy đủ A, B, C.

## Đích đến của bước kế tiếp

- `tools/live_configs.py` parse được với Python 3.11 (`ruff check` không còn `invalid-syntax`).
- `python -m pytest` vẫn 289 test pass sau khi sửa.
- `handoff.md` và `nhat-ki.md` được cập nhật theo quy trình dưới đây.

## Quy trình cuối mỗi session

1. Push code lên `main` (theo lời kiệt ngày 16/12/2026), kiểm tra không có conflict. Không force-push, không viết lại lịch sử.
2. Cập nhật `handoff.md`: ghi đè "Trạng thái hiện tại", "File đã chỉnh sửa trong session này" và "Bước tiếp theo"
   (kèm "Đích đến"). Chỉ cập nhật sau khi đã push và không có conflict.
3. Thêm một mục mới vào cuối `nhat-ki.md` theo mẫu trong file đó. Không sửa hay xóa mục cũ.
4. Khi người dùng nói "kết thúc session", làm bước 2 và 3 lần cuối rồi mới kết thúc.
