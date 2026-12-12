# GĐ4: nhận dạng thời gian thực từ camera (07/12/2026)

Pipeline: trình duyệt lấy camera → nén JPEG → WebSocket tới **backend Python cục bộ (127.0.0.1)** → MediaPipe
Holistic → cổng xác thực keypoint → `OnlineRecognizer` (cửa sổ trượt) → gom câu → LLM ghép câu (hoặc mock).

**Chưa test với webcam thật.** Mọi số liệu ở đây đến từ video QIPEDC và camera giả của Chrome. Hướng dẫn tự chạy
với webcam và gửi lại số liệu: [webcam.md](webcam.md).

Báo cáo sinh tự động (chạy lại được):

| báo cáo | lệnh | nội dung |
|---|---|---|
| [parity_1280x720.md](parity_1280x720.md), [parity_640x360.md](parity_640x360.md) | `python -m tools.mediapipe_parity` | MediaPipe web và Python (bước 1) |
| [noise_floor.md](noise_floor.md) | `python -m tools.noise_floor` | mức nền nhiễu của MediaPipe; nhiễu giả lập so với nhiễu thật |
| [live_configs_v1.md](live_configs_v1.md) | (lần 1, ngưỡng cũ) | chọn cấu hình frame, lần 1 |
| [live_configs.md](live_configs.md) | `python -m tools.live_configs` | chọn cấu hình frame, lần 2 (tiêu chí mới) |
| [fps_robustness.md](fps_robustness.md) | `python -m tools.fps_robustness` | gloss khi FPS xử lý còn 8/10/15 |
| [../gd2/stress.md](../gd2/stress.md) | `python -m training.stress` | bài chịu nhiễu, có nhiễu MediaPipe thật |
| [live_e2e.md](live_e2e.md) | `python -m tools.live_e2e` | đầu-cuối với camera giả: FPS, thời gian từng bước |
| (phiên của bạn) | `python -m tools.live_report` | tóm tắt trace phiên live gần nhất |

## 1. Vì sao MediaPipe chạy ở backend Python, không ở trình duyệt

Kế hoạch ban đầu (06/12, [gd4_notes.md](../gd4_notes.md)) là chạy MediaPipe trên trình duyệt, chỉ gửi keypoint.
Điều kiện là phải qua bài so khớp web và Python với ngưỡng đặt trước. Kết quả trên 10 video QIPEDC, 1066 frame,
cùng frame, cùng mốc thời gian, cùng file model, MediaPipe 1.3.0 cả hai phía (640×360; 1280×720 tương tự):

| tiêu chí | ngưỡng | web CPU (WASM) | web GPU (WebGL) |
|---|---|---|---|
| sai số TB từng điểm, khối xấu nhất | ≤ 0.02 | 0.008 ✅ | 0.046 ❌ |
| sai số p95, khối xấu nhất | ≤ 0.05 | 0.12 ❌ (tay) | 0.18 ❌ |
| tay bị khuất lệch | ≤ 5% | 1.3% ✅ | 5.8% ❌ |
| cùng argmax từng cửa sổ (LSTM / Transformer) | ≥ 95% | 100% / 100% ✅ | 99.2% / 99.2% ✅ |
| chuỗi gloss giống hệt | ≥ 9/10 | 10/10 ✅ | 10/10 ✅ |
| thời gian MediaPipe mỗi frame p50 | — | 236 ms (≈ 4.5 FPS) | 117 ms (≈ 7.7 FPS) |

Cả hai bản web trượt ngưỡng keypoint và **không nhanh hơn** Python trên máy này, nên lý do chọn trình duyệt
(tốc độ) không còn. Bạn đồng ý chuyển sang MediaPipe ở backend Python cục bộ. Lợi ích thêm: keypoint lúc chạy
thật đến từ **đúng bản MediaPipe đã dùng để trích dữ liệu huấn luyện**.

> Ghi chú về ngưỡng p95 0.05 ở bảng trên: mục 3 cho thấy chính MediaPipe Python, so với chính nó qua JPEG 95, đã
> có p95 tay 0.134. Tức ngưỡng 0.05 thấp hơn mức nhiễu nội tại của MediaPipe. Kết luận "web trượt" vẫn đúng vì web
> GPU lệch có hệ thống (mặt lệch đều 0.016, pose z) và cả hai bản đều chậm hơn, nhưng riêng tiêu chí p95 tay thì
> quá chặt.

## 2. Bảo mật và giới hạn

**Frame chỉ an toàn khi trình duyệt và backend chạy trên cùng một máy.** Frame camera đi dạng JPEG qua
WebSocket không mã hóa (`ws://`). Trên loopback, dữ liệu không ra card mạng. Nếu mở cổng ra LAN thì bất kỳ ai
trong mạng đều xem được ảnh camera. Vì vậy:

- **Chỉ bind loopback.** `LIVE_HOST` chỉ nhận `127.0.0.1`, `::1`, `localhost`. Validator trong
  `backend/config.py` từ chối `0.0.0.0` và IP LAN. `backend/live/server.py:run()` kiểm tra lại trước khi chạy
  uvicorn. Test: `tests/test_live.py` (`test_default_bind_is_loopback`, `test_non_loopback_bind_rejected`, `test_run_binds_loopback_and_refuses_otherwise`).
- **Chặn truy cập từ trang khác.** `TrustedHostMiddleware` chỉ nhận Host loopback (chống DNS rebinding). WebSocket
  kiểm tra Origin phải là loopback cùng cổng. Mỗi lúc chỉ một phiên camera.
- **Frame chỉ ở trong bộ nhớ.** Không ghi đĩa, không log nội dung. Frame lỗi chỉ được ghi kích thước. Trace
  (`logs/live_trace.jsonl`) chỉ có số liệu: số frame, FPS, thời gian từng bước, nguồn ghép câu. Không có ảnh,
  keypoint, gloss hay câu tiếng Việt. Test: `test_session_never_writes_frames`, `test_pipeline_drops_stale_frames_and_processes_latest`.
- **Không dồn frame.** Hàng đợi độ dài 1: frame mới thay frame cũ chưa xử lý (`LatestSlot`). Số frame bị bỏ được
  ghi vào trace (`frames.dropped`, `frames.dropped_since_last`). Trình duyệt cũng bỏ frame mới khi frame trước
  chưa gửi xong (`client.skipped`).
- **Chỉ gửi chuỗi gloss dạng văn bản lên LLM.** Không gửi video hay keypoint ra ngoài.

## 3. Tiêu chí so khớp keypoint: lịch sử và lý do sửa

**Lần 1 (ngưỡng cũ, đặt trước khi chạy):** so cấu hình frame (độ phân giải × JPEG) với cấu hình gốc 1280×720
không nén. Ngưỡng giống bài so khớp web: sai số TB ≤ 0.02, **p95 ≤ 0.05**, tay khuất lệch ≤ 5%, cùng argmax ≥ 95%,
chuỗi gloss giống hệt ≥ 9/10. **Kết quả: cả 11 cấu hình đều trượt p95**, kể cả 1280×720 JPEG 90
(p95 tay 0.150), dù gloss giống 100% cửa sổ và 10/10 video. Chi tiết: [live_configs_v1.md](live_configs_v1.md).

**Lý do sửa:** đo mức nền nhiễu ([noise_floor.md](noise_floor.md)). Lấy cùng frame gốc, so MediaPipe trên frame đó
với MediaPipe trên chính frame đó sau một thay đổi không nhìn thấy được:

| phép thử | p95 tay | p50 / p95 / p99 điểm tay (gộp) | frame tay "nhảy" | tay khuất lệch |
|---|---|---|---|---|
| JPEG chất lượng 95, cùng độ phân giải | **0.134** | 0.006 / 0.063 / 0.164 | 2.3% | 5.7% |
| dịch ảnh 1 pixel theo chiều ngang | 0.129 | 0.006 / 0.056 / 0.135 | 1.6% | 7.5% |

Mức nền p95 tay là 0.134, gấp 2,7 lần ngưỡng 0.05. Phần lớn sai số đến từ những frame MediaPipe "nhảy" cả bàn
tay khoảng 0.12 vai (chủ yếu theo trục y), xảy ra ở khoảng 2% frame. Với một thay đổi không nhìn thấy, MediaPipe
đã vượt ngưỡng cũ, nên ngưỡng 0.05 không phân biệt được cấu hình tốt với cấu hình xấu. Chính tiêu chí tay khuất
≤ 5% cũng thấp hơn mức nền (5.7–7.5%).

**Thời điểm sửa:** 07/12/2026, **sau khi** thấy lần 1 trượt hết. Vì sửa sau khi thấy kết quả, kết quả lần 1 và
ngưỡng cũ được giữ nguyên (`live_configs_v1.*`, cột "đạt (cũ)" trong `live_configs.md`).

**Tiêu chí lần 2:**
- **Chính, mức gloss** (giữ ngưỡng cũ): cùng dự đoán ≥ 95% cửa sổ và chuỗi gloss giống hệt ≥ 9/10 video, với mọi
  gói mô hình.
- **Keypoint:** p95 tay ≤ 1.2 × mức nền = 1.2 × 0.1339 = **0.1607**.
- Chọn cấu hình **nhanh nhất** (p50 giải mã + MediaPipe) đạt cả hai. *(Quy tắc chọn này đã sửa ngày 11/12/2026,
  xem mục 4.)*

## 4. Chọn cấu hình frame (lần 2)

Chạy với gói mới nhất (`…-20261207-1328`, mục 5). Mọi cấu hình chạy xen kẽ trên cùng video để thời gian đo
trong cùng trạng thái máy. Chi tiết: [live_configs.md](live_configs.md).

**Quy tắc chọn (sửa 11/12/2026):** trong các cấu hình đạt cả hai tiêu chí, một cấu hình chỉ được coi là **nhanh hơn
khi chênh lệch lớn hơn sai số đo**. Sai số đo = nửa khoảng tin cậy 95% của hiệu p50 (giải mã + MediaPipe), lấy mẫu lại
theo video (bootstrap 2 000 lần; theo video vì frame trong cùng video không độc lập). Các cấu hình không chậm hơn
cấu hình nhanh nhất quá sai số đo coi là nhanh như nhau; trong nhóm đó chọn biên an toàn gloss lớn nhất (chuỗi gloss
giống, rồi cùng dự đoán, của gói kém nhất), rồi JPEG chất lượng cao hơn.

Lý do sửa: quy tắc cũ ("nhanh nhất") chọn q70 dù q70 chỉ nhanh hơn q90 khoảng 1 ms/frame, trong khi q70 sát ngưỡng
gloss (LSTM 9/10 chuỗi, Transformer 96% cửa sổ) và sai "ông bà" ở 8 FPS (mục 5). Lần chọn trước theo quy tắc cũ:
q70 (p50 103.3 ms so với q90 104.4 ms).

Chạy lại với quy tắc mới ([live_configs.md](live_configs.md)):

| cấu hình | JPEG KB | giải mã + MediaPipe p50 ms | p95 tay | cùng dự đoán LSTM · TF | chuỗi gloss LSTM · TF | đạt |
|---|---|---|---|---|---|---|
| **1280×720 q90** | 44 | 103.3 | 0.150 | 99% · 99% | 10/10 · 10/10 | ✅ **chọn** |
| 1280×720 q80 | 34 | 102.5 | 0.166 | 99% · 98% | 10/10 · 10/10 | ❌ keypoint |
| 1280×720 q70 | 29 | 101.2 | 0.126 | 99% · 96% | 9/10 · 10/10 | ✅ |
| 640×360 (không nén, q90/80/70) | 10–16 | 93–96 | 0.167–0.189 | 99–100% · 89–97% | 10/10 · 9/10 | ❌ |
| 480×270 (không nén, q90/80/70) | 6–10 | 93–95 | 0.178–0.223 | 98–99% · 89% | 10/10 · 9/10 | ❌ |

q70 nhanh hơn q90 **2.08 ms** (p50), sai số đo **3.86 ms**: không coi là nhanh hơn. Hai cấu hình nhanh như nhau, q90
có biên an toàn gloss lớn hơn (10/10 chuỗi, 99% cửa sổ với cả hai gói), nên **chọn 1280×720 JPEG 90**. Đây là mặc
định trong code và `.env.example` (`LIVE_JPEG_QUALITY=90`).

Ghi chú: p95 tay của q70 thấp hơn q80 và q90. Đây là dao động của MediaPipe, không có nghĩa nén mạnh hơn thì tốt hơn
(sai số TB tay: q90 0.021 < q70 0.027).

640×360 và 480×270 trượt cả keypoint lẫn Transformer (89% cửa sổ), mà cũng không nhanh hơn: thời gian
MediaPipe gần như không phụ thuộc độ phân giải đầu vào (Holistic tự thu ảnh về cỡ đầu vào của model).
MediaPipe 1.3.0 (Tasks API) không còn `model_complexity`, nên không thử được model nhẹ hơn.

## 5. Nhiễu MediaPipe thật, bài chịu nhiễu và huấn luyện lại

**Nhiễu giả lập so với nhiễu thật** (độ dời mỗi điểm tay, 3D, đơn vị bề rộng vai, gộp mọi điểm tay; chi tiết ở
[noise_floor.md](noise_floor.md)):

| | riêng từng frame p50 / p95 / p99 | toàn phần (cả xoay, co giãn, dịch) p50 / p95 / p99 |
|---|---|---|
| **MediaPipe thật (JPEG 95)** | **0.006 / 0.063 / 0.164** | |
| giả lập 1× | 0.015 / 0.028 / 0.034 | 0.129 / 0.355 / 0.451 |
| giả lập 2,5× | 0.038 / 0.070 / 0.084 | 0.320 / 0.882 / 1.121 |
| 1× + nhiễu thật 1× | 0.026 / 0.053 / 0.118 | 0.138 / 0.362 / 0.430 |
| 1× + nhiễu thật 2× | 0.044 / 0.099 / 0.194 | 0.139 / 0.340 / 0.434 |

Hai cách gộp cho hai con số khác nhau: "p95 tay" ở mục 3 là p95 của từng video rồi lấy video xấu nhất (0.134);
gộp mọi điểm tay của mọi video thì p95 là 0.063. Bảng này dùng cách gộp để so được với nhiễu giả lập.

- Phần **toàn phần** của giả lập (mô phỏng người ký khác: xoay, co giãn, dịch cả cửa sổ) lớn hơn nhiễu MediaPipe
  nhiều. Phần này không phải nhiễu theo frame.
- Phần **riêng từng frame** mới so được với dao động của MediaPipe. Ở p95, mức 1× (0.028) nhỏ hơn thật (0.063), còn
  2,5× (0.070) mới ngang thật. Ở **p99, mọi mức Gauss đều nhỏ hơn thật gấp 2–5 lần** (0.034–0.084 so với 0.164).
  Nhiễu thật có đuôi dài: phần lớn frame gần như không lệch, khoảng 2% frame cả bàn tay nhảy ~0.12 vai (chủ yếu
  trục y), và tay khuất lệch ~3–6% frame. Nhiễu Gauss không tạo ra kiểu sai số này.

**Đã làm:** thêm mô hình nhiễu đo được (`training/data.py`, `MP_NOISE`, `mediapipe_noise()`): dao động thường,
cú nhảy cả bàn tay theo đợt và mất tay ngắn, với tham số lấy từ `noise_floor.json`. Nhiễu này được dùng:
- trong augmentation, với xác suất 0.5 mỗi cửa sổ, mức 1×;
- trong bài chịu nhiễu, ở hai mức 1× và 2× (2× = gấp đôi biên độ và tần suất nhảy/mất tay).

Sau đó huấn luyện lại (gói `lstm/transformer-voc3-bootstrap-20261207-1328`, cũng có tăng cường FPS 8–15).

**Bài chịu nhiễu** ([../gd2/stress.md](../gd2/stress.md), 6 gói, 40 cửa sổ/gloss mỗi mức): mọi gói đạt 100% ở
cả nhiễu thật 1× và 2×. Các mức Gauss 1,5–2,5× đạt ≥ 99,1%. Bài này đã bão hòa với mô hình bootstrap, vì mô hình
đã học chính các video này. Nó chỉ cho thấy nhiễu kiểu MediaPipe không làm vỡ mô hình, chưa nói được độ chính xác
trên người ký mới.

**FPS xử lý 8/10/15** ([fps_robustness.md](fps_robustness.md), 10 video QIPEDC, MediaPipe chạy lại trên đúng
các frame được giữ, trên cả 1280×720 q90 và q70):

| gói | q90: 8 / 10 / 15 FPS giống FPS gốc | q70: 8 / 10 / 15 FPS giống FPS gốc | q70: đúng nhãn ở FPS gốc |
|---|---|---|---|
| LSTM `…1930` (cũ) | 9 / 10 / 10 | 10 / 10 / 10 | 10/10 |
| LSTM `…1249` (FPS 8–15) | 9 / 10 / 10 | 10 / 10 / 10 | 10/10 |
| **LSTM `…1328`** (FPS 8–15 + nhiễu thật, đang dùng) | **10 / 10 / 10** | 9 / 9 / 9 | 9/10 |
| Transformer `…1930` | 10 / 10 / 10 | 9 / 10 / 9 | 9/10 |
| Transformer `…1249` | 10 / 10 / 10 | 9 / 10 / 9 | 10/10 |
| Transformer `…1328` | 10 / 10 / 10 | 9 / 10 / 9 | 10/10 |

- Trên q90 ([fps_robustness_1280x720_q90.md](fps_robustness_1280x720_q90.md)), gói LSTM mới sửa được lỗi của
  gói cũ: "ông bà" mất ở 8 FPS. Mọi gói đạt 10/10 ở 10 và 15 FPS.
- Trên q70 ([fps_robustness.md](fps_robustness.md)), mọi gói vẫn ≥ 9/10, nhưng lỗi xuất hiện nhiều hơn. LSTM
  `…1328` mất "chúng tôi" ngay ở FPS gốc. Transformer đọc "ông bà" thành "em trai" hoặc không ra gloss ở 8/15 FPS.
  Đây là thêm một dấu hiệu q70 sát ngưỡng hơn q90 (mục 4).

## 6. FPS: vì sao trước đây ~10 FPS và thời gian từng bước

**Hiện tượng:** cùng MediaPipe Python, cùng frame 1280×720, các lần đo khác nhau cho kết quả rất khác:

| lần đo | MediaPipe p50 ms/frame |
|---|---|
| bài so khớp (bước 1) | 92.8 |
| `live_configs` lần 1 | 27–30 |
| đo lại khi đang huấn luyện song song | 97.9 |
| đo lại khi máy không chạy việc gì của mình (14:05) | 92.7 |
| `live_configs` lần 2 (14:05–14:36) | 96 |
| thử A/B trên cùng một video, chạy liên tiếp | 30.5 – 52.1 (p95 tới 96) |

**Kết luận:** trước đây ~10 FPS là vì MediaPipe mất ~95 ms/frame. Máy này (i9-13900H, cắm sạc, chế độ điện năng
"Cân đối") có hai trạng thái: ~30 ms và ~95 ms/frame, chuyển qua lại theo thời gian. Ở GĐ2 đã thấy hiện tượng này
(26–103 ms tùy chế độ điện năng). Đã loại trừ ba nguyên nhân:
- **Cách đo:** cùng một đoạn code cho cả hai mức.
- **Việc chạy song song:** chậm cả khi không huấn luyện.
- **Nhân hiệu năng (P-core) hay nhân tiết kiệm (E-core):** ghim tiến trình vào P-core vẫn 90–98 ms.

Nguyên nhân thật chưa xác định được. Nhiều khả năng là giới hạn điện năng hoặc nhiệt của máy (ví dụ chế độ quạt
hoặc hiệu năng trong MyASUS). Các bước khác trong pipeline chỉ mất vài ms (bảng dưới), nên FPS gần như do
MediaPipe quyết định: ~30 FPS lý thuyết ở trạng thái nhanh, ~10 FPS ở trạng thái chậm.

**Thời gian từng bước** được đo trong pipeline live và ghi vào trace (`stage.<bước>.ms_p50/p95`, mỗi 10 s và khi
kết thúc phiên), đồng thời hiện trên giao diện ("Thời gian từng bước"):

| bước | khóa trong trace | đo ở |
|---|---|---|
| nén JPEG | `client.encode_ms_p50` | trình duyệt |
| chờ trong hàng đợi | `stage.wait` | từ lúc nhận frame đến lúc luồng MediaPipe lấy |
| giải mã JPEG | `stage.decode` | `backend/live/pipeline.py` |
| MediaPipe Holistic | `stage.mediapipe` | như trên |
| cổng xác thực keypoint | `stage.validate` | `backend/live/session.py` |
| chuẩn hóa / đặc trưng | `stage.features` | `backend/recognition/online.py` |
| mô hình nhận dạng | `stage.model` | như trên (chỉ ở frame tới lượt suy luận) |
| chờ gửi WebSocket | `stage.ws_queue` | `backend/live/server.py` |
| gửi WebSocket | `stage.ws_send` | như trên |
| tổng ở backend | `stage.backend_total` | từ lúc nhận frame đến lúc gửi xong keypoint |

**Đầu-cuối với camera giả** ([live_e2e.md](live_e2e.md)): Chrome headless phát lại video QIPEDC 1280×720 làm camera,
qua máy chủ live thật (127.0.0.1, LLM mock):

45 s, frame gửi 1280×720 JPEG 70, tối đa 15 FPS, gói LSTM `…1328`. Trung bình các mục đo 10 s:

| chỉ số | TB | min | max |
|---|---|---|---|
| FPS camera | 29.0 | 24.4 | 30.1 |
| FPS trình duyệt gửi | 11.6 | 10.1 | 12.9 |
| **FPS backend xử lý** | **10.2** | 4.6 | 12.9 |
| MediaPipe p50 ms | 71.4 | 37.2 | 192.7 |
| nén JPEG ở trình duyệt (p50) ms | 19.3 | 13.5 | 27.4 |

Thời gian từng bước (200 frame cuối, ms):

| bước | p50 | p95 |
|---|---|---|
| nén JPEG (trình duyệt, headless) | 19.3 | |
| chờ trong ô (độ dài 1) | 0.1 | 20.7 |
| giải mã JPEG | 4.2 | 10.4 |
| **MediaPipe Holistic** | **37.2** | **69.2** |
| cổng xác thực keypoint | 0.3 | 0.6 |
| chuẩn hóa + nội suy cửa sổ (frame có suy luận) | 2.4 | 6.8 |
| mô hình LSTM (frame có suy luận) | 4.9 | 12.2 |
| chờ + gửi WebSocket | 0.2 + 0.3 | 0.6 + 0.7 |
| tổng ở backend (nhận frame → gửi xong keypoint) | 47.5 | 97.4 |

- Frame: backend nhận 402, xử lý 338, bỏ ở backend 64 (16%, do hàng đợi độ dài 1), bỏ ở trình duyệt 278.
  Keypoint bị cổng xác thực loại: 0/338.
- Câu: cả 4 câu đúng ("Chúng tôi đi học.", "Bạn hiểu.", "Mẹ sức khỏe.", "Tạm biệt"). Đây chỉ là pipeline chạy thông
  (mô hình đã học các video này).
- MediaPipe chiếm ~80% thời gian ở backend. Nén JPEG ở trình duyệt (~19 ms, Chrome headless) là bước lớn thứ hai, và
  là lý do trình duyệt bỏ frame: frame trước chưa gửi xong thì bỏ frame mới. Mọi bước khác cộng lại dưới 15 ms.
- Trong 45 s, MediaPipe p50 theo từng mục 10 s dao động 37–193 ms, đúng hiện tượng hai trạng thái ở trên. Vì vậy FPS
  xử lý trung bình chỉ 10.2 dù 200 frame cuối chỉ cần ~47 ms mỗi frame (≈ 20 FPS lý thuyết).

> Lần chạy đầu cho thấy "gửi WebSocket 0 ms" và tổng là bội số của 15.6 ms. Nguyên nhân: Python 3.12 trên Windows
> dùng `time.monotonic()` = GetTickCount64, độ phân giải 15.6 ms. Ngoài ra bước "chờ" còn trừ lẫn hai đồng hồ. Đã
> chuyển mọi phép đo khoảng thời gian trong pipeline và máy chủ sang `time.perf_counter()`. Số liệu ở trên lấy sau
> khi sửa.

## 7. Còn lại

- **Webcam thật chưa được test.** Bạn tự chạy theo [webcam.md](webcam.md) rồi gửi lại `python -m tools.live_report`.
- ~~Chọn lại q70 hay q90~~: đã chọn q90 (11/12/2026), quy tắc chọn đã sửa (mục 4).
- Mô hình vẫn là bootstrap, học từ 30 video QIPEDC, chưa có người ký thật. Mọi bài ở đây đo độ bền của pipeline,
  không đo độ chính xác. Các lựa chọn ở GĐ2 vẫn **TẠM THỜI**.
- Trạng thái máy chậm (~95 ms/frame) chưa rõ nguyên nhân. Nếu webcam thật cũng chỉ ~10 FPS, thử chế độ hiệu năng
  cao trong Windows/MyASUS.
