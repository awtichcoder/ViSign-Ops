# handoff.md: bàn giao giữa các phiên làm việc

Người hoặc AI mở phiên sau: đọc file này trước, rồi đọc mục cuối của [nhat-ki.md](nhat-ki.md).
File này chỉ giữ **trạng thái hiện tại**; lịch sử nằm ở `nhat-ki.md`.

## Trạng thái hiện tại

- **Nhánh này: `claude/project-thread-5e25wy`** (tách từ `main` ở `b4728d5`, 18/12/2026): phần phía ViSign của việc ghép với
  ObservantAI (repo của Khoa), làm theo lời kiệt "làm bên repo của tôi". Chưa gộp vào `main`, chưa mở PR. Chi tiết ở mục
  "Ghép ObservantAI" dưới đây. Các phiên đêm vẫn làm trên `main` như cũ.
- **Nhánh đang làm (các phiên khác):** `main`. Theo lời kiệt ngày 16/12/2026, việc làm đẩy thẳng lên `main` ("main lun").
  Nhánh `kiet` trên remote dừng ở `26dbad9`, cũ hơn `main`. Nhánh `khoa` chưa có trên remote.
- **Commit code mới nhất:** `3399a8d` trên `main` (18/12/2026, phiên đêm): ruff và sửa lỗi `F821`
  trong `backend/keypoints/validator.py`, không đổi hành vi. Trước đó: `8872812` (thêm `CHAY.md`), `b351fbd` (ghép GĐ7 12/12).
- **Tiến độ dự án:** GĐ1–GĐ6 xong (phần LLM chạy bằng mock). GĐ7: script, kế hoạch phân tích chốt trước
  ([docs/gd7/ke_hoach_phan_tich.md](docs/gd7/ke_hoach_phan_tich.md)), ước tính chi phí và lệnh kiểm tra máy đã xong.
  **Chưa gọi LLM thật lần nào, chưa có kết quả.**
- **Thiết kế GĐ7 hiện hành là bản 12/12** (trước đây chỉ nằm trên máy kiệt, chưa commit, các phiên cloud 16–17/12 không biết):
  cổng phát hành kiểm định không thua kém (`backend/release/noninferiority.py`), bộ chuỗi gloss v2 (1200 chuỗi) cho cổng,
  `--budget-usd` bắt buộc khi chạy thật, `--pilot` (8 câu ngoài bộ đánh giá), seed đánh giá chưa dùng (A 7001; B 7301/7401;
  C 7001–7003). Theo kế hoạch, **chỉ lần chạy đủ đầu tiên với LLM thật được báo cáo**: chạy thử dùng `--pilot`, không dùng
  `--limit` trên bộ đánh giá.
- **Kiểm tra phiên 17/12/2026 07:00 (máy kiệt, Windows, Python 3.12.10):**
  - `python -m pytest`: **319 test pass**.
  - `python -m tools.gd7_preflight`: mọi dòng ✅ trừ `MOCK_LLM: true` (đúng: chờ `llm_ping`). Giá model lấy từ bảng giá trong
    `monitoring.toml`; gói `lstm-voc3-bootstrap-20261207-1328`, 30/30 keypoint và 30/30 video QIPEDC đã có trên máy.
  - `experiments.gloss_sequences --check`: v1, v2 khớp.
  - `.env` có đủ `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `OPENAI_MODEL` (không in giá trị). Chưa có `MOCK_LLM`,
    `LLM_REASONING_EFFORT`, `LLM_MAX_TOKENS`. Chưa chạy `backend.llm_ping`.
  - Bản sao lưu phần việc 12/12 trước khi ghép: `git stash list` → `GD7 local 2026-12-12 (backup truoc khi ghep)`
    (chỉ trên máy kiệt). Xóa bằng `git stash drop` khi kiệt thấy không cần nữa.
- **Kiểm tra phiên đêm 18/12/2026 (máy cloud, không gọi LLM):** `pytest` **319 test pass** trên Python 3.11 và 3.12.
  `ruff check` không còn lỗi `F` (pyflakes); còn 135 cảnh báo kiểu viết (`ISC004`, `RUF046`, …) cố ý không sửa (xem `nhat-ki.md` 17/12 06:30).
- **Kiểm tra trên nhánh này (18/12/2026, máy cloud, Python 3.12):** `pytest` **338 test pass** (319 cũ + 19 mới);
  `ruff check` sạch trên các file mới và đã sửa.
- **Đang chờ người dùng:**
  - kiệt đồng ý bắt đầu gọi LLM thật (tốn tiền: dự kiến khoảng 34 USD, ngân sách đề nghị 52 USD, xem
    [docs/gd7/uoc_tinh_chi_phi.md](docs/gd7/uoc_tinh_chi_phi.md));
  - chạy thử với webcam thật theo [docs/gd4/webcam.md](docs/gd4/webcam.md);
  - quay mẫu S01 (train/test) để thoát chế độ bootstrap của GĐ2;
  - bảng nhãn và link dữ liệu Multi-VSL từ nhóm tác giả ([docs/data_sources.md](docs/data_sources.md)).

## Danh sách file hiện tại

| file / thư mục | vai trò |
|---|---|
| `README.md` | tổng quan, bảng tiến độ GĐ1–GĐ7, lệnh chạy từng giai đoạn |
| `handoff.md`, `nhat-ki.md` | bàn giao giữa các phiên và nhật ký kỹ thuật (quy trình ở cuối file này) |
| `CHAY.md` | lệnh PowerShell từng bước để chạy chương trình live trên máy kiệt |
| `.env.example` | mẫu cấu hình; `.env` thật không commit |
| `pyproject.toml` | cấu hình pytest (`testpaths = tests`) và ruff (dòng 120) |
| `backend/schemas/` | schema Pydantic: `KeypointFrame`, `GlossPrediction`, `SignTranslation` |
| `backend/keypoints/` | bố cục, chuẩn hóa, cổng xác thực keypoint, cửa sổ 80 frame |
| `backend/recognition/` | đặc trưng, LSTM/Transformer, gói mô hình, nhận dạng trực tuyến, `GlossValidator` |
| `backend/llm/`, `backend/config.py` | `LLMClient`, backend OpenAI và mock, đọc `.env` |
| `backend/compose/` | prompt, cache, retry, fallback, gom câu |
| `backend/live/` | máy chủ FastAPI + WebSocket (chỉ 127.0.0.1) |
| `backend/observability/` | tracing OpenTelemetry, Monitor, cảnh báo (`resources/monitoring.toml`) |
| `backend/release/` | stable/canary, cổng phát hành (kiểm định không thua kém: `noninferiority.py`), router theo phiên, rollback (`resources/releases.toml`) |
| `data_collection/` | quay webcam, trích keypoint, sổ đồng ý, Multi-VSL |
| `training/` | huấn luyện, đánh giá, kiểm tra chịu nhiễu, độ trễ |
| `tools/` | công cụ đo GĐ4–GĐ6 (parity, FPS, Phoenix, bơm lỗi, cổng phát hành, kịch bản canary); `gd7_preflight.py` kiểm tra máy trước GĐ7; `gate_aa.py` A/A và cỡ mẫu cho cổng |
| `experiments/` | script thí nghiệm GĐ7 A/B/C, bộ chuỗi gloss cố định v1 (A, B) và v2 (cổng), `estimate.py` (token, chi phí), `report.py` |
| `frontend/` | giao diện React (trang live, dashboard `/monitor.html`) |
| `integrations/observant_ai/` | cầu nối sang ObservantAI của Khoa: 4 tool chỉ đọc cho ViSign, `services.visign.yaml` mẫu, README |
| `tests/` | 18 file test pytest (338 test) |
| `docs/gd2` … `docs/gd7` | kết quả và thiết kế từng giai đoạn; `docs/gd7/README.md` là kế hoạch và cách chạy, `ke_hoach_phan_tich.md` là kế hoạch phân tích chốt trước, `uoc_tinh_chi_phi.md`, `gate_aa.md` |

## File đã chỉnh sửa trong session này

Phiên 18/12/2026 (máy cloud, nhánh `claude/project-thread-5e25wy`), commit `ee22cf1`:
- `backend/live/server.py`: thêm `GET /health` (`status` ok | degraded, `service`, `checks`: model, llm, session,
  alerts_active, alerts_critical). Chỉ đọc trạng thái có sẵn, không gọi LLM, không mở phiên.
- `integrations/observant_ai/`: `visign_tools.py` (4 tool async cùng tên và hình dạng output với ObservantAI, kèm
  `stage_origin_hint`), `services.visign.yaml`, `README.md`.
- `tests/test_live.py` (2 test `/health`), `tests/test_observant_ai.py` (17 test mới).
- `handoff.md`, `nhat-ki.md`.

## Bước tiếp theo

Không đổi so với 17/12. Máy kiệt đã đủ mọi thứ trừ phần cấu hình LLM thật; **không còn việc nào làm được trên máy cloud mà
không cần khóa LLM, máy hay dữ liệu của kiệt** (phiên tự động sau nên báo lại thay vì bịa việc). **Mọi bước từ 2 trở đi tốn tiền: chỉ làm khi kiệt đồng ý.**
Theo [docs/gd7/README.md](docs/gd7/README.md) §6 (PowerShell, trong `.venv`, ở thư mục repo):

1. **`.env`** (kiệt tự sửa, không dán khóa vào chat): thêm `LLM_REASONING_EFFORT=low`, `LLM_MAX_TOKENS=2000`. Có giá riêng
   của endpoint thì thêm `LLM_PRICE_INPUT_PER_1M`, `LLM_PRICE_OUTPUT_PER_1M` (không có thì dùng giá niêm yết trong `monitoring.toml`).
2. **Thử kết nối:** `python -m backend.llm_ping --max-tokens-param max_completion_tokens --max-tokens 500`. Thành công thì
   đặt `MOCK_LLM=false`, chạy lại `python -m tools.gd7_preflight` (mọi dòng ✅).
3. **Chạy thử ngoài bộ đánh giá, ước tính lại chi phí:**
   ```powershell
   python -m experiments.exp_a_retry --pilot --budget-usd 1
   python -m experiments.estimate --measured experiments/results/exp_a_retry_<...>_ledger.jsonl
   ```
   Không dùng `--limit 5` để chạy thử: nó lấy câu trong bộ đánh giá, trái với kế hoạch phân tích.
4. **Chạy đủ** (C khoảng 101 phút, tối đa khoảng 5 giờ; không dùng máy làm việc khác). Bị dừng thì chạy lại đúng lệnh đó.
   ```powershell
   python -m experiments.exp_a_retry --budget-usd 6
   python -m experiments.exp_b_tool_validation --budget-usd 6
   python -m experiments.exp_c_canary --budget-usd 40
   python -m experiments.report --a experiments/results/exp_a_retry_<...>.json `
                                --b experiments/results/exp_b_tool_validation_<...>.json `
                                --c experiments/results/exp_c_canary_<...>.json
   ```
5. **Commit kết quả:** `experiments/results/*.json`, `*.md` (không có `_MOCK`), `docs/gd7/results.md` + biểu đồ; cập nhật bảng
   tiến độ GĐ7 trong `README.md` và hai file bàn giao.
6. Không bắt buộc để xong GĐ7: chạy webcam thật ([docs/gd4/webcam.md](docs/gd4/webcam.md)), quay mẫu S01, xin dữ liệu Multi-VSL.

## Ghép ObservantAI (nhánh này)

Kế hoạch đầy đủ nằm ở Claude Doc "Kế hoạch ghép ObservantAI với ViSign Ops" của kiệt. Phía ViSign đã xong trên nhánh này.
Phía ObservantAI (đọc khóa `kind`, gọi 4 hàm khi `kind: visign_live`, thêm câu về `stage_origin_hint` vào system prompt) là
phần của Khoa, xem `integrations/observant_ai/README.md`. Repo của Khoa chỉ được đọc, không sửa.

Mặc định đơn giản nhất đã chọn để làm được ngay (đổi được nếu Khoa muốn khác):
- Giữ ObservantAI 4 tool, phân biệt bằng `kind: visign_live` trong file services (model 4B kém đi khi thêm tool).
- Bản adapter nằm trong repo này, chỉ cần stdlib + `httpx` để Khoa chép sang hoặc import.
- `get_overview` trả `stage_origin_hint` thay cho `slow_origin_hint`; `daily_tokens` không làm `warn`.
- ViSign chạy cổng 8100 (`LIVE_PORT=8100`), ObservantAI 8000, cùng một máy, agent chạy ngoài Docker.

Còn phải chốt với Khoa:
1. ViSign là dự án thật đầu tiên của ObservantAI hay là đích thứ hai bên cạnh sandbox.
2. Đồng ý dùng khóa `kind` trong file services không.
3. Khoa chép `visign_tools.py` sang repo ObservantAI hay import từ repo này.
4. Làm ngay trên v4 hay chờ v5.
5. Máy nào chạy Ollama (cần cùng máy với ViSign vì ViSign chỉ nghe 127.0.0.1).
6. Quy ước commit và nhánh bên repo Khoa (Khoa không dùng dòng `Co-Authored-By: Claude`; kiệt đã tạo nhánh `visign-adapter`).
7. Tên repo `Obsevant_AI` viết thiếu chữ "r".

Việc kế tiếp phía ViSign: kiệt xem nhánh này, quyết định gộp vào `main` hay mở PR; sau khi Khoa ghép thì chạy thử thật với
`tools/alert_drills.py` để xem agent trả lời đúng khâu gốc.

## Đích đến của bước kế tiếp

- `docs/gd7/results.md` có số của LLM thật cho A, B, C (không có dòng cảnh báo mock).
- Bảng tiến độ trong `README.md` ghi GĐ7 ✅.

## Quy trình cuối mỗi session

1. Push code lên `main` (theo lời kiệt ngày 16/12/2026), kiểm tra không có conflict. Không force-push, không viết lại lịch sử.
2. Cập nhật `handoff.md`: ghi đè "Trạng thái hiện tại", "File đã chỉnh sửa trong session này" và "Bước tiếp theo"
   (kèm "Đích đến"). Chỉ cập nhật sau khi đã push và không có conflict.
3. Thêm một mục mới vào cuối `nhat-ki.md` theo mẫu trong file đó. Không sửa hay xóa mục cũ.
4. Khi người dùng nói "kết thúc session", làm bước 2 và 3 lần cuối rồi mới kết thúc.
