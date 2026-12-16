# handoff.md: bàn giao giữa các phiên làm việc

Người hoặc AI mở phiên sau: đọc file này trước, rồi đọc mục cuối của [nhat-ki.md](nhat-ki.md).
File này chỉ giữ **trạng thái hiện tại**; lịch sử nằm ở `nhat-ki.md`.

## Trạng thái hiện tại

- **Nhánh đang làm:** `main`. Theo lời kiệt ngày 16/12/2026, việc làm đẩy thẳng lên `main` ("main lun").
  Nhánh `kiet` trên remote dừng ở `26dbad9`, cũ hơn `main`. Nhánh `khoa` chưa có trên remote.
- **Commit code mới nhất:** `1703bdf` trên `main` (17/12/2026): thí nghiệm C dùng `LIVE_BUNDLE` và dừng ngay khi thiếu gói/video.
- **Tiến độ dự án:** GĐ1–GĐ6 xong (phần LLM chạy bằng mock). GĐ7 (thí nghiệm A, B, C): script, mẫu báo cáo và lệnh kiểm tra
  máy đã xong, cả đường ống đã chạy trọn bằng mock. **Chưa chạy với LLM thật, chưa có kết quả.**
  **Phần còn lại của dự án chỉ chạy được trên máy kiệt** (endpoint LLM thật, gói mô hình, webcam): xem "Bước tiếp theo".
- **Kiểm tra phiên 17/12/2026 06:30 (máy cloud):**
  - `python -m pytest`: **297 test pass** trên cả Python 3.11.18 và 3.13.18.
  - `experiments.gloss_sequences --check`: `khớp`. `ruff check` không còn lỗi `invalid-syntax`.
  - Thử trọn GĐ7 bằng mock với dữ liệu tải trên cloud (30 video QIPEDC qua bản sao SignConnect, trích keypoint, một gói LSTM
    bootstrap train tạm, **không commit**): A chạy hết; B chạy hết cả phần gloss và keypoint; C chạy hết cổng phát hành và
    rollback của cả 5 kịch bản (A/A, gói yếu, prompt bỏ ví dụ, schema sai, độ trễ; mỗi kịch bản 1 vòng ≤ 90 s);
    `experiments.report --allow-mock` sinh đủ bảng và 3 biểu đồ. Cổng phát hành chặn đúng 3 canary lỗi, cho qua A/A và độ trễ;
    kịch bản độ trễ bị rollback sau 59 s. Số mock chỉ để kiểm tra đường ống, không dùng làm kết quả.
- **Đang chờ người dùng (phiên tự động không làm được):**
  - cấu hình endpoint LLM thật trong `.env` (`MOCK_LLM=false`) để chạy GĐ7 thật;
  - phần keypoint của thí nghiệm B và thí nghiệm C cần gói `models/recognizer/lstm-voc3-bootstrap-20261207-1328/` và
    `data/` (video QIPEDC) trên máy của kiệt;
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
| `tools/` | công cụ đo GĐ4–GĐ6 (parity, FPS, Phoenix, bơm lỗi, cổng phát hành, kịch bản canary); `gd7_preflight.py` kiểm tra máy trước GĐ7 |
| `experiments/` | script thí nghiệm GĐ7 A/B/C, bộ chuỗi gloss cố định, `report.py` |
| `frontend/` | giao diện React (trang live, dashboard `/monitor.html`) |
| `tests/` | 17 file test pytest (297 test) |
| `docs/gd2` … `docs/gd7` | kết quả và thiết kế từng giai đoạn; `docs/gd7/README.md` là kế hoạch thí nghiệm |

## File đã chỉnh sửa trong session này

- `tools/live_configs.py`: tách biểu thức `jpeg_kb` ra biến để parse được trên Python 3.11.
- 41 file `.py`: `ruff check --fix` loại an toàn (sắp xếp import, bỏ nháy ở annotation, `datetime.UTC`, f-string thừa);
  không dùng `--unsafe-fixes`, giữ mọi chú thích `noqa`.
- `tools/gd7_preflight.py` (mới), `tests/test_gd7_preflight.py` (mới): kiểm tra máy trước GĐ7.
- `experiments/exp_c_canary.py`, `tools/canary_drills.py`: gói stable qua `bundle_path` (`LIVE_BUNDLE`), kiểm tra gói và video
  trước khi chạy; `tests/test_experiments.py`: thêm 2 test.
- `README.md`, `docs/gd7/README.md` §6: thêm bước `python -m tools.gd7_preflight`, ghi phiên bản Python đã kiểm thử.
- `handoff.md`, `nhat-ki.md`: cập nhật theo quy trình.

## Bước tiếp theo

Mọi việc làm được trên máy cloud đã xong. **Phần còn lại là của kiệt, trên máy có gói mô hình và dữ liệu** (PowerShell, trong
`.venv` của dự án, ở thư mục repo):

1. **Lấy code mới và kiểm tra máy.**
   ```powershell
   git checkout main; git pull
   python -m pytest                         # 297 test phải pass
   python -m tools.gd7_preflight            # sửa từng dòng ❌ theo "cách sửa" in ra
   ```
2. **Cấu hình endpoint thật.** Điền `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` trong `.env` (không commit, không dán
   khóa vào chat), rồi `python -m backend.llm_ping`. Thành công thì đặt `MOCK_LLM=false` và chạy lại `tools.gd7_preflight`.
   Nên điền thêm `LLM_PRICE_INPUT_PER_1M`, `LLM_PRICE_OUTPUT_PER_1M` để báo cáo có chi phí.
3. **Chạy thử nhỏ, xem token thật:** `python -m experiments.exp_a_retry --limit 5` (40 lượt gọi). Xem token và lỗi trong file
   `.md` in ra trước khi chạy đủ.
4. **Chạy đủ ba thí nghiệm** (theo `docs/gd7/README.md` §6; C khoảng 1 giờ 40 phút, không dùng máy làm việc khác):
   ```powershell
   python -m experiments.exp_a_retry
   python -m experiments.exp_b_tool_validation
   python -m experiments.exp_c_canary
   python -m tools.canary_aa_permute --raw-dir logs/exp_c_raw/<lần chạy C> --no-docs
   python -m experiments.report --a experiments/results/exp_a_retry_<...>.json `
                                --b experiments/results/exp_b_tool_validation_<...>.json `
                                --c experiments/results/exp_c_canary_<...>.json
   ```
   Bị dừng giữa chừng (hết hạn mức, endpoint lỗi): A và C chạy tiếp bằng `--resume <file _raw.jsonl>`; B chạy lại.
5. **Commit kết quả:** `experiments/results/*.json`, `*.md` (không có `_MOCK`) và `docs/gd7/results.md` + biểu đồ, rồi cập nhật
   bảng tiến độ GĐ7 trong `README.md` và hai file bàn giao.
6. Không bắt buộc để xong GĐ7: chạy webcam thật ([docs/gd4/webcam.md](docs/gd4/webcam.md)), quay mẫu S01, xin dữ liệu Multi-VSL.

## Đích đến của bước kế tiếp

- `docs/gd7/results.md` có số của LLM thật cho A, B, C (không có dòng cảnh báo mock).
- Bảng tiến độ trong `README.md` ghi GĐ7 ✅.

## Quy trình cuối mỗi session

1. Push code lên `main` (theo lời kiệt ngày 16/12/2026), kiểm tra không có conflict. Không force-push, không viết lại lịch sử.
2. Cập nhật `handoff.md`: ghi đè "Trạng thái hiện tại", "File đã chỉnh sửa trong session này" và "Bước tiếp theo"
   (kèm "Đích đến"). Chỉ cập nhật sau khi đã push và không có conflict.
3. Thêm một mục mới vào cuối `nhat-ki.md` theo mẫu trong file đó. Không sửa hay xóa mục cũ.
4. Khi người dùng nói "kết thúc session", làm bước 2 và 3 lần cuối rồi mới kết thúc.
