# handoff.md: bàn giao giữa các phiên làm việc

Người hoặc AI mở phiên sau: đọc file này trước, rồi đọc mục cuối của [nhat-ki.md](nhat-ki.md).
File này chỉ giữ **trạng thái hiện tại**; lịch sử nằm ở `nhat-ki.md`.

## Trạng thái hiện tại

- **Nhánh đang làm:** `kiet` (tách từ `main` tại commit `587c80b`). Nhánh `khoa` chưa có trên remote.
- **Commit mới nhất đã push:** `741670d` trên `origin/kiet` (16/12/2026, thêm handoff.md và nhat-ki.md). Commit nền là `587c80b` trên `main`
  ("GĐ6: cổng kiểm tra trước phát hành, ngưỡng số gloss mỗi frame, 100 câu với LLM thật; chuẩn bị GĐ7", 12/12/2026).
- **Tiến độ dự án:** GĐ1–GĐ6 xong (phần LLM chạy bằng mock). GĐ7 (thí nghiệm A, B, C) có script và mẫu báo cáo,
  **chưa chạy với LLM thật**, chưa có kết quả.
- **Đang chờ người dùng (phiên tự động không làm được):**
  - cấu hình endpoint LLM thật trong `.env` (`MOCK_LLM=false`) để chạy GĐ7;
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

- `handoff.md`: tạo mới, trạng thái hiện tại của dự án.
- `nhat-ki.md`: tạo mới, mục đầu tiên.
- `README.md`: thêm một dòng trỏ tới hai file trên (mục "Làm việc theo phiên").

Không đổi code.

## Bước tiếp theo

Các bước dưới đây chạy được **không cần LLM thật, webcam hay dữ liệu mới**. Làm theo thứ tự, trên nhánh `kiet`.

1. **Kiểm tra bộ test.** Tạo venv, cài `backend/requirements.txt` và `data_collection/requirements.txt`, chạy
   `python -m pytest`. Test nào hỏng thì ghi lại tên và lỗi vào `nhat-ki.md`, sửa nếu lỗi nằm ở code (không sửa test cho xanh).
2. **Kiểm tra bộ chuỗi gloss cố định.** `python -m experiments.gloss_sequences --check` phải in `khớp`.
3. **Chạy thử đường ống GĐ7 bằng mock** (chỉ để bắt lỗi script, không lấy số):
   - `python -m experiments.exp_a_retry --plan`, `python -m experiments.exp_b_tool_validation --plan`,
     `python -m experiments.exp_c_canary --plan`: đối chiếu số lần gọi với bảng ở `docs/gd7/README.md` §6;
   - `python -m experiments.exp_a_retry --allow-mock --limit 5 --faults bad_json,reinterpret,ok`;
   - `python -m experiments.exp_b_tool_validation --allow-mock --limit 5`.
   File `_MOCK` sinh ra **không commit**. Lỗi gặp phải thì sửa code và thêm test.
4. Nếu các bước trên xong mà người dùng đã cấu hình endpoint thật: chạy `python -m backend.llm_ping`, rồi
   `python -m experiments.exp_a_retry --limit 5` theo `docs/gd7/README.md` §6 và xem token thật trước khi chạy đủ.

## Đích đến của bước kế tiếp

- `python -m pytest` pass toàn bộ trên nhánh `kiet` (hoặc có danh sách test hỏng kèm nguyên nhân trong `nhat-ki.md`).
- `experiments.gloss_sequences --check` in `khớp`.
- Ba lệnh `--plan` chạy xong và số khớp bảng §6; hai lệnh `--allow-mock` chạy hết không ném lỗi, kết quả có hậu tố `_MOCK`
  và không bị đưa vào `git status` để commit.
- `handoff.md` và `nhat-ki.md` được cập nhật theo quy trình dưới đây.

## Quy trình cuối mỗi session

1. Push code lên nhánh của mình (`kiet` hoặc `khoa`), kiểm tra không có conflict. Không push thẳng lên `main`.
2. Cập nhật `handoff.md`: ghi đè "Trạng thái hiện tại", "File đã chỉnh sửa trong session này" và "Bước tiếp theo"
   (kèm "Đích đến"). Chỉ cập nhật sau khi đã push và không có conflict.
3. Thêm một mục mới vào cuối `nhat-ki.md` theo mẫu trong file đó. Không sửa hay xóa mục cũ.
4. Khi người dùng nói "kết thúc session", làm bước 2 và 3 lần cuối rồi mới kết thúc.
