# ViSign Ops

Dịch ngôn ngữ ký hiệu tiếng Việt (biến thể miền Nam) **thời gian thực qua webcam**: nhận dạng
30 từ ký hiệu từ keypoint MediaPipe, ghép thành câu tiếng Việt tự nhiên bằng LLM, hiển thị và
đọc thành tiếng. Trọng tâm là phần vận hành (Ops):
- **Đầu ra có cấu trúc**: mọi đầu ra của công cụ và LLM được xác thực bằng Pydantic, có retry và fallback, và lỗi được ghi log.
- **Khả năng giám sát**: tracing OpenTelemetry + Phoenix, dashboard độ trễ và chi phí, cảnh báo.
- **Triển khai canary**: định tuyến một phần phiên sang bản mới, tự rollback khi xấu đi.

Đồ án sinh viên. Chỉ xử lý chiều ký hiệu → tiếng Việt, chạy trên CPU laptop.

```
webcam (trình duyệt) ─JPEG, WebSocket 127.0.0.1─► MediaPipe Holistic (backend Python) ─► KeypointFrame ✔ ─► LSTM/Transformer ─► GlossPrediction ✔
                                (công cụ 1)                (công cụ 2)
      ─► gom câu ─► LLM ─► SignTranslation ✔ (retry/fallback/cache) ─► hiển thị + giọng nói
✔ = xác thực bằng schema Pydantic, lỗi ghi vào logs/*.jsonl (JSON lines)
```

## Tiến độ

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| GĐ1 | Thu dữ liệu, trích keypoint, schema `KeypointFrame`, từ điển 30 từ miền Nam, cửa sổ 80 frame | ✅ xong |
| GĐ2 | Huấn luyện và đánh giá mô hình nhận dạng (LSTM, Transformer), schema `GlossPrediction`, độ trễ cửa sổ trượt | ✅ xong (bootstrap, chờ dữ liệu tự quay) |
| GĐ3 | `.env`, `LLMClient`, `MOCK_LLM`, ghép câu có retry, fallback, cache, log | ✅ xong (mock; chờ cấu hình endpoint) |
| GĐ4 | Backend FastAPI + WebSocket (MediaPipe ở backend cục bộ), frontend React | ✅ xong ([kết quả](docs/gd4/README.md)) |
| GĐ5 | Tracing OpenTelemetry + Phoenix cục bộ, dashboard, cảnh báo theo quy tắc | ✅ xong (mock; [kết quả](docs/gd5/README.md)) |
| GĐ6 | Phiên bản (gói + prompt + schema), cổng kiểm tra trước phát hành, canary theo phiên, rollback tự động/thủ công | ✅ xong (mock; [kết quả](docs/gd6/README.md)) |
| GĐ7 | Thí nghiệm A, B, C | ⏳ đã chốt kế hoạch phân tích, chưa chạy với LLM thật ([kế hoạch](docs/gd7/ke_hoach_phan_tich.md), [cách chạy](docs/gd7/README.md)) |

## Làm việc theo phiên

Mở phiên mới thì đọc [handoff.md](handoff.md) (đang làm gì, tới đâu, bước tiếp theo) và mục cuối của
[nhat-ki.md](nhat-ki.md) (lịch sử và lý do các quyết định). Cuối mỗi phiên: push lên nhánh của mình, cập nhật `handoff.md`,
thêm một mục vào `nhat-ki.md`.

## Cài đặt

Yêu cầu: Python 3.11+ (đã kiểm thử 3.12 trên Windows 11; bộ test chạy cả 3.11 và 3.13 trên Linux), webcam.

```powershell
git clone https://github.com/awtichcoder/ViSign-Ops.git
cd ViSign-Ops
python -m venv .venv
.venv\Scripts\activate
pip install -r data_collection\requirements.txt
python -m pytest
```

### Cấu hình `.env`
Tạo `.env` từ mẫu rồi điền giá trị. File này đã nằm trong `.gitignore`: **không commit, không
dán khóa vào issue hay chat**.
```powershell
copy .env.example .env
```
GĐ1–GĐ2 chưa cần `.env`. Từ GĐ3, `MOCK_LLM` **mặc định là true**: chưa khai báo thì không gọi API thật,
không tốn token. Đặt `MOCK_LLM=false` khi muốn dùng endpoint thật. Trước đó nên chạy `python -m backend.llm_ping`
để kiểm tra kết nối.

## Chạy GĐ1: thu dữ liệu

Chi tiết ở [data_collection/README.md](data_collection/README.md).
```powershell
# 1. tải 30 video tham chiếu QIPEDC (miền Nam) và trích keypoint
python -m data_collection.download_references
python -m data_collection.extract_videos

# 2. đăng ký người tham gia (sau khi ký phiếu docs/consent_form_vi.md), rồi quay
python -m data_collection.consent add --signer S01 --handedness right
python -m data_collection.record --signer S01 --all --samples 40

# 3. kiểm tra dữ liệu, thời lượng ký, độ giống nhau giữa các từ
python -m data_collection.stats --target 40
python -m data_collection.sign_durations --source self
python -m data_collection.compare_signs
```
Trong cửa sổ quay: SPACE bắt đầu/tạm dừng, V xem video mẫu, R xoá mẫu vừa quay, N/P đổi từ, Q thoát.
Mỗi mẫu dài 2.67 s, được nội suy về 80 frame.

Quay theo phiên (ILY và tập test webcam của S01). Mỗi phiên chỉ có một split:
```powershell
python -m data_collection.record_session --signer S01 --split train           # ILY 20 mẫu (train)
python -m data_collection.record_session --signer S01 --split test            # ILY 5 + 30 từ × 5 (test)
python -m data_collection.record_session --signer S01 --split test --resume   # tiếp phiên đang dở
python -m data_collection.record_session --check                              # test có tách khỏi train không
```
Thứ tự các lượt được trộn. V xem video mẫu (ILY hiện mô tả hình tay). Mỗi lượt quay 2.67 s qua pipeline live
với JPEG 90. Sau khi quay, xem lại khung xương: ENTER/K để giữ, R để quay lại. Mẫu được lưu ngay, nên thoát
giữa chừng không mất gì. Script cảnh báo khi MediaPipe p50 > 60 ms. Mẫu test nằm ở `data/raw/self_test/` và
không bao giờ được nạp vào train.

Bộ Multi-VSL (WACV 2025) phục vụ huấn luyện nhiều người ký. **Dữ liệu này không nằm trong repo:**
```powershell
python -m data_collection.multi_vsl fetch-splits     # CSV chia dữ liệu của tác giả (không có video)
python -m data_collection.multi_vsl check-splits
python -m data_collection.multi_vsl select           # cần data/external/multi_vsl/label_map.json (từ tác giả)
python -m data_collection.multi_vsl extract          # sau khi tải video center vào data/external/multi_vsl/videos/center/
python -m data_collection.multi_vsl compare --md docs/multi_vsl/region_check.md
```

## Chạy GĐ2: huấn luyện và đánh giá

Chi tiết ở [training/README.md](training/README.md), kết quả ở [docs/gd2/README.md](docs/gd2/README.md).
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r training\requirements.txt
python -m training.train            # LSTM + Transformer -> models/recognizer/<gói>/
python -m training.stress           # so sánh độ bền khi nhiễu tăng
python -m training.latency --bundle models\recognizer\<gói> --stride-ms 167 --n-stable 2 --apply
python -m data_collection.attempts  # tỷ lệ mẫu bị loại sau buổi quay
```
Khi chưa có mẫu tự quay, mô hình được huấn luyện ở chế độ *bootstrap* (chỉ có 30 video QIPEDC). Kết quả
khi đó chỉ để kiểm thử kỹ thuật.

## Chạy GĐ3: ghép câu bằng LLM

Chi tiết ở [backend/README.md](backend/README.md).
```powershell
pip install -r backend\requirements.txt
python -m backend.compose "chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55"
python -m backend.compose --mock --faults bad_json,ok "bạn:0.9|hiểu:0.8"   # xem retry + log lỗi
python -m backend.llm_ping                                                 # kiểm tra kết nối endpoint
```

## Chạy GĐ4: giao diện live

Chi tiết ở [backend/README.md](backend/README.md) và [docs/gd4/README.md](docs/gd4/README.md).
```powershell
pip install -r backend\requirements.txt
cd frontend; npm install; npm run build; cd ..
python -m backend.live            # mở http://127.0.0.1:8000, bấm "Bật camera"
```
- Máy chủ **chỉ nghe trên 127.0.0.1**. Frame camera chỉ đi từ trình duyệt tới backend trên cùng máy, chỉ nằm trong
  bộ nhớ, không ghi đĩa. Frame chỉ an toàn khi trình duyệt và backend cùng chạy trên một máy.
- Câu tự kết thúc khi dừng ký 1,5 s, hoặc bấm "Kết thúc câu" (Enter). Bật "Đọc thành tiếng" để nghe câu
  (cần giọng tiếng Việt trong hệ điều hành).
- Thanh số liệu ở cuối trang: FPS camera, FPS gửi, FPS xử lý, số frame bị bỏ, thời gian MediaPipe; bấm
  "Thời gian từng bước" để xem nén JPEG, giải mã, MediaPipe, chuẩn hóa, mô hình, gửi WebSocket.
- **Chưa test với webcam thật.** Tự chạy và gửi lại số liệu theo [docs/gd4/webcam.md](docs/gd4/webcam.md).

Công cụ đo của GĐ4:
```powershell
python -m tools.mediapipe_parity      # so khớp MediaPipe web và Python
python -m tools.noise_floor           # mức nền nhiễu của MediaPipe (JPEG 95, dịch 1 pixel)
python -m tools.live_configs          # độ phân giải × JPEG so với cấu hình gốc (tiêu chí theo mức nền)
python -m tools.fps_robustness        # chuỗi gloss ở 8/10/15 FPS so với FPS gốc
python -m tools.live_e2e              # FPS đầu-cuối với camera giả của Chrome
python -m tools.live_report           # tóm tắt trace phiên live gần nhất (để gửi lại)
```

## Chạy GĐ5: giám sát

Chi tiết (kiến trúc, cây span, danh sách cảnh báo và ngưỡng, ảnh dashboard) ở [docs/gd5/README.md](docs/gd5/README.md).
```powershell
pip install -r backend\requirements.txt                  # thêm opentelemetry-sdk + exporter OTLP
python -m venv .venv-phoenix; .venv-phoenix\Scripts\python -m pip install arize-phoenix   # Phoenix: môi trường riêng
python -m tools.phoenix_local       # cửa sổ 1: Phoenix http://127.0.0.1:6006 (chỉ máy này, telemetry tắt)
python -m backend.live              # cửa sổ 2: live http://127.0.0.1:8000, dashboard http://127.0.0.1:8000/monitor.html
python -m tools.alert_drills --repeat 3   # bơm lỗi kích hoạt từng cảnh báo, đo thời gian phát hiện (thí nghiệm C)
python -m tools.monitor_screenshot        # chụp dashboard khi chạy camera giả
```
- Trace và Phoenix **chỉ ở 127.0.0.1** (`OTEL_ENDPOINT` không nhận địa chỉ khác). Trace không chứa frame, keypoint
  thô hay khóa API (có test kiểm tra); gloss và đầu vào/ra LLM dạng văn bản có trong span (tắt bằng `TRACE_CAPTURE_TEXT=false`).
- Quy tắc cảnh báo và bảng giá token ở `backend/resources/monitoring.toml`; cảnh báo ghi `logs/alerts.jsonl`, hiện trên
  dashboard và trang live.

## Chạy GĐ6: cổng phát hành, canary và rollback

Chi tiết (thiết kế, ngưỡng, kết quả kịch bản) ở [docs/gd6/README.md](docs/gd6/README.md).
- Phiên bản stable/canary, tỷ lệ canary (mặc định 10%, chia theo phiên) và ngưỡng rollback ở
  `backend/resources/releases.toml`. Hiện canary tắt (chưa có ứng viên).
- Canary chỉ nhận phiên khi đã đạt cổng kiểm tra offline (`python -m tools.release_gate`). Chưa đạt thì 100% phiên vào stable.
- Dashboard `/monitor.html`: stable và canary cạnh nhau, nút rollback; nhật ký `logs/rollbacks.jsonl`.
```powershell
python -m tools.release_gate                        # chấm [versions.canary] so với stable trên tập test cố định
python -m backend.release status
python -m backend.release rollback --reason "..."   # máy chủ không chạy thì ghi trạng thái cho lần khởi động sau
python -m backend.release resume --reason "..."
$env:LIVE_MAX_SESSIONS=8; python -m backend.live    # cho phép nhiều phiên, rồi phát lại lưu lượng:
python -m tools.replay_traffic --parallel 8 --duration 120
python -m tools.canary_drills --rounds 3             # kịch bản rollback (hiệu chỉnh) -> docs/gd6/drills.md
python -m tools.canary_drills --gate                 # cổng phát hành trên từng kịch bản -> docs/gd6/gate.md
```

## Thí nghiệm GĐ7

Cách chạy: [docs/gd7/README.md](docs/gd7/README.md). Kế hoạch phân tích đăng ký trước: [ke_hoach_phan_tich.md](docs/gd7/ke_hoach_phan_tich.md).
Chi phí ước tính: [uoc_tinh_chi_phi.md](docs/gd7/uoc_tinh_chi_phi.md). Script dừng khi sắp vượt ngân sách; chạy lại cùng lệnh thì làm tiếp.
Script thí nghiệm **từ chối chạy khi `MOCK_LLM=true`**, trừ khi có cờ `--allow-mock`. Khi đó kết quả bị đánh
dấu `llm_backend: mock`, có hậu tố `_MOCK` và không được commit.
```powershell
python -m tools.gd7_preflight                               # máy đã đủ điều kiện chưa (thư viện, .env, gói, video), không gọi LLM
python -m experiments.estimate                              # token và chi phí ước tính, không gọi LLM
python -m experiments.exp_a_retry --plan                    # số lần gọi ước lượng, không gọi LLM (mọi script đều có)
python -m experiments.exp_a_retry --pilot --budget-usd 1    # chạy thử 8 câu ngoài bộ đánh giá
python -m experiments.exp_a_retry --budget-usd 6            # A: không retry / 1 / 3 / 3 kèm báo lỗi, x VALIDATION_LEVEL
python -m experiments.exp_b_tool_validation --budget-usd 6  # B: bật/tắt xác thực đầu ra công cụ, thường và bơm lỗi 5%, 20%
python -m experiments.exp_c_canary --budget-usd 40          # C: cổng phát hành + A/A + 4 kịch bản, canary 50%, seed mới
python -m experiments.report --a <...>.json --b <...>.json --c <...>.json      # bảng + biểu đồ -> docs/gd7/
python -m experiments.exp_a_retry --allow-mock --faults bad_json,reinterpret,ok   # chỉ thử pipeline
```

## Cấu trúc

```
backend/           schema Pydantic, chuẩn hóa + xác thực keypoint, log lỗi, từ điển gloss
  schemas/keypoint.py      KeypointFrame
  keypoints/               layout (bố cục), normalize (chuẩn hóa), validator (cổng xác thực),
                           window (cửa sổ 80 frame, đoạn ký, nội suy theo thời gian)
  validation_log.py        log lỗi xác thực JSON lines (dùng chung mọi bước)
  resources/vocab.json     v4: 30 gloss VSL (miền Nam, mã video QIPEDC) + "ILY" (ASL, nhóm asl_extra), cách viết chấp nhận, từ cấm
  schemas/gloss.py         GlossPrediction
  recognition/             đặc trưng, LSTM/Transformer, gói mô hình, nhận dạng trực tuyến, GlossValidator
  schemas/translation.py   SignTranslation (kiểm tra theo đầu vào, chống suy diễn)
  config.py                cấu hình .env (pydantic-settings), redact khóa
  llm/                     LLMClient, backend OpenAI và mock
  compose/                 prompt, cache, retry, fallback, gom câu
  llm_ping.py              kiểm tra kết nối endpoint
data_collection/   quay webcam (record, record_session theo phiên), trích keypoint từ video, sổ đồng ý,
                   thống kê, log lần quay, multi_vsl (nạp/lọc/đối chiếu bộ Multi-VSL)
training/          huấn luyện, đánh giá theo nhóm, kiểm tra chịu nhiễu, dò độ trễ
backend/live/      máy chủ live: FastAPI + WebSocket, hàng đợi 1 frame, MediaPipe ở luồng riêng, trace
backend/observability/  GĐ5: tracing OpenTelemetry, Monitor (số liệu dashboard), cảnh báo theo quy tắc, mốc so sánh
  resources/monitoring.toml  quy tắc cảnh báo, bảng giá token
backend/release/   GĐ6: phiên bản stable/canary, cổng phát hành, router theo phiên, so sánh + rollback, CLI
  resources/releases.toml    phiên bản, tỷ lệ canary, điều kiện cổng, ngưỡng rollback
tools/             công cụ đo GĐ4 (so khớp, cấu hình frame, FPS, đầu-cuối), GĐ5 (Phoenix, bơm lỗi, chụp dashboard),
                   GĐ6 (cổng phát hành, phát lại lưu lượng, kịch bản canary)
frontend/          giao diện React (camera -> JPEG -> WebSocket; gloss, câu, giọng nói, FPS), trang kiểm thử parity/
experiments/       script thí nghiệm GĐ7 A/B/C, bộ chuỗi gloss cố định, báo cáo (chặn mock nếu không có --allow-mock)
docs/              nguồn dữ liệu, phiếu đồng ý, kết quả thí nghiệm
data/  models/  logs/      sinh ra khi chạy, không commit
```

## Quyền riêng tư
- Chỉ lưu keypoint, không lưu video người tham gia; dữ liệu gắn mã giả danh.
- Chỉ chuỗi gloss dạng văn bản được gửi tới LLM. Không gửi video hay keypoint ra ngoài.
- `.env` (khóa API) nằm trong `.gitignore` và không bao giờ được in ra log hay trace.
- Trace (OpenTelemetry) chỉ gửi tới Phoenix trên 127.0.0.1; Phoenix chạy với telemetry tắt. Span không chứa frame,
  keypoint hay khóa.

## Nguồn dữ liệu
- Video tham chiếu QIPEDC (Bộ GD&ĐT, biến thể miền Nam), có bản sao SignConnect (MIT).
- VOYA_VSL (MIT).
- Dữ liệu tự quay, có phiếu đồng ý.
- Multi-VSL (Dinh et al., WACV 2025), dùng theo sự cho phép của nhóm tác giả.

Video QIPEDC không được đưa vào repo; script sẽ tải về khi chạy. Xem [docs/data_sources.md](docs/data_sources.md).

**Multi-VSL không nằm trong repo.** Repo không chứa video Multi-VSL, keypoint trích từ video Multi-VSL hay
bảng nhãn tác giả gửi, và không phân phối lại chúng. Nhóm tác giả cho phép đồ án dùng bộ dữ liệu qua email
(chỉ cho học tập/nghiên cứu phi thương mại, phải trích dẫn bài báo, không phân phối lại video hay keypoint). Sự
cho phép này **không chuyển cho người khác được**: ai muốn chạy lại phần Multi-VSL phải tự xin phép nhóm tác giả.
Liên hệ qua [repo của tác giả](https://github.com/Etdihatthoc/Multi-VSL_WACV_2025).
