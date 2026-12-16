# handoff.md: bàn giao giữa các phiên làm việc

Người hoặc AI mở phiên sau: đọc file này trước, rồi đọc mục cuối của [nhat-ki.md](nhat-ki.md).
File này chỉ giữ **trạng thái hiện tại**; lịch sử nằm ở `nhat-ki.md`.

## Trạng thái hiện tại

- **Nhánh đang làm:** `main`. Theo lời kiệt ngày 16/12/2026, việc làm đẩy thẳng lên `main` ("main lun").
  Nhánh `kiet` trên remote đang trùng `main` tại `26dbad9`. Nhánh `khoa` chưa có trên remote.
- **Commit code mới nhất:** `587c80b` ("GĐ6: cổng kiểm tra trước phát hành …", 12/12/2026). Các commit sau đó chỉ đổi
  `handoff.md`, `nhat-ki.md`, `README.md`.
- **Tiến độ dự án:** GĐ1–GĐ6 xong (phần LLM chạy bằng mock). GĐ7 (thí nghiệm A, B, C) có script và mẫu báo cáo,
  **chưa chạy với LLM thật**, chưa có kết quả.
- **Kết quả pytest phiên 17/12/2026 (máy cloud, Python 3.13, chưa cài thư viện của dự án):** 72 test pass, 1 fail,
  9 file test không nạp được. Cả 10 chỗ hỏng đều do **thiếu thư viện**, không phải lỗi code:
  - thiếu `pydantic_settings`: `test_compose`, `test_experiments`, `test_llm`, `test_release_gate`;
  - thiếu `fastapi`: `test_live`, `test_live_tools`;
  - thiếu `cv2` (opencv-python): `test_monitoring`, `test_release`, và test fail
    `test_multi_vsl_and_sessions.py::test_live_prep_matches_live_frame_path`;
  - thiếu `torch`: `test_recognition`.
  `experiments.gloss_sequences --check` và ba lệnh `--plan` của GĐ7 cũng dừng ở `import pydantic_settings`.
- **Đang chờ người dùng (phiên tự động không làm được):**
  - đồng ý cho phiên cloud cài thư viện trong `backend/`, `data_collection/`, `training/requirements.txt` để chạy hết test;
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

- `handoff.md`: cập nhật trạng thái, kết quả pytest, bước tiếp theo; quy trình đổi sang làm trên `main`.
- `nhat-ki.md`: thêm mục 17/12/2026.

Không đổi code (các chỗ hỏng đều do thiếu thư viện, không có lỗi code nào để sửa).

## Bước tiếp theo

Các bước dưới đây chạy được **không cần LLM thật, webcam hay dữ liệu mới**, nhưng **cần cài thư viện** của dự án.
Làm theo thứ tự, trên `main`.

1. **Cài thư viện rồi chạy lại test.** Tạo venv, cài `backend/requirements.txt`, `data_collection/requirements.txt` và
   `training/requirements.txt` (torch bản CPU là đủ), chạy `python -m pytest`. Phiên cloud chỉ cài khi kiệt đồng ý.
   Test nào vẫn hỏng thì ghi tên và lỗi vào `nhat-ki.md`, sửa nếu lỗi nằm ở code (không sửa test cho xanh).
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

- `python -m pytest` pass toàn bộ trên `main` (hoặc có danh sách test hỏng kèm nguyên nhân trong `nhat-ki.md`).
- `experiments.gloss_sequences --check` in `khớp`.
- Ba lệnh `--plan` chạy xong và số khớp bảng §6; hai lệnh `--allow-mock` chạy hết không ném lỗi, kết quả có hậu tố `_MOCK`
  và không bị đưa vào `git status` để commit.
- `handoff.md` và `nhat-ki.md` được cập nhật theo quy trình dưới đây.

## Quy trình cuối mỗi session

1. Push code lên `main` (theo lời kiệt ngày 16/12/2026), kiểm tra không có conflict. Không force-push, không viết lại lịch sử.
2. Cập nhật `handoff.md`: ghi đè "Trạng thái hiện tại", "File đã chỉnh sửa trong session này" và "Bước tiếp theo"
   (kèm "Đích đến"). Chỉ cập nhật sau khi đã push và không có conflict.
3. Thêm một mục mới vào cuối `nhat-ki.md` theo mẫu trong file đó. Không sửa hay xóa mục cũ.
4. Khi người dùng nói "kết thúc session", làm bước 2 và 3 lần cuối rồi mới kết thúc.
