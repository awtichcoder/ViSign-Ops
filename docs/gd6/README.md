# GĐ6: canary và rollback

Phiên bản phát hành = bộ **(gói mô hình nhận dạng + phiên bản prompt + phiên bản schema)**. Có hai phiên bản: stable
và canary. Router chia lưu lượng theo **phiên**: một phiên (một kết nối camera) giữ một phiên bản từ đầu đến cuối.
Canary bị rollback tự động khi kém hơn stable quá ngưỡng, hoặc thủ công bằng dòng lệnh và nút trên dashboard.

## 1. Thiết kế

```
 trình duyệt / camera giả ──WS /ws──► máy chủ live ──► ReleaseManager.assign(mã phiên)
                                          │                 │  hash(mã phiên) < canary_percent% ? canary : stable
                                          │                 ▼
                                          │       LiveSession(gói, composer của phiên bản đó)   ← giữ tới khi đóng
                                          │         │ frame xong / gloss / câu xong
                                          │         ▼
                                          │   VersionStats[stable | canary]  (cửa sổ trượt 15 phút)
                                          │         │ mỗi giây (nhịp tick của các phiên)
                                          │         ▼
                                          │   compare(stable, canary) ── vi phạm + đủ mẫu ──► rollback tự động
                                          │                                                   │
 dashboard /monitor.html ◄─ GET /api/release ─┤      POST /api/release/rollback ◄── nút "Rollback canary"
 python -m backend.release rollback ──────────┘      (hoặc ghi thẳng file trạng thái nếu máy chủ không chạy)
                                                                  │
                                    logs/rollbacks.jsonl (thời điểm, lý do, chỉ số hai bên)
                                    logs/release_state.json (canary đã tắt: khởi động lại vẫn tắt)
```

- **Khai báo phiên bản:** [`backend/resources/releases.toml`](../../backend/resources/releases.toml) (`RELEASE_CONFIG_PATH`).
  `bundle` là tên thư mục trong `models/recognizer`, `latest:lstm` hoặc đường dẫn. `prompt` lấy trong
  `backend/compose/prompt.py` (`PROMPTS`), `schema` lấy trong `backend/schemas/translation.py` (`SCHEMAS`). Phiên bản
  prompt/schema không tồn tại thì máy chủ báo lỗi ngay lúc khởi động. Hiện chưa có ứng viên canary nên canary để
  `enabled = false`: 100% phiên vào stable.
- **Mỗi phiên bản có bộ thành phần riêng:** gói mô hình (hai phiên bản cùng gói thì dùng chung một bản đã nạp) và
  `SentenceComposer` riêng (prompt, schema, cache riêng). LLM client, MediaPipe, cổng xác thực keypoint dùng chung:
  chúng không thuộc phiên bản.
- **Router theo phiên:** `bucket(mã phiên) = sha256(mã phiên) mod 10 000 / 100`, vào canary nếu nhỏ hơn
  `canary_percent` (mặc định 10). Chọn một lần lúc mở phiên. Khi canary bị rollback giữa chừng, phiên đang chạy trên
  canary vẫn giữ canary tới khi đóng (đúng yêu cầu "giữ nguyên phiên bản từ đầu đến cuối"); chỉ phiên **mới** vào
  stable. Vì vậy "số phiên bị ảnh hưởng" là số phiên đã vào canary tới lúc rollback.
- **Nhãn phiên bản trên mọi span:** span gốc của frame và câu mang `release.name` (stable/canary), `visign.version`
  (`<gói>+prompt-<p>+schema-<s>`), `visign.version.model/prompt/schema`. Span con thừa hưởng nhãn từ span cha (bộ xử lý
  span `_CommonAttributes`), nên các span `compose`, `llm.attempt`, `compose.fallback`, `mediapipe`… đều có nhãn.
  Test: `test_session_spans_carry_their_own_version`. Tin `hello` gửi trình duyệt cũng có phiên bản; trang live hiện
  "Phiên bản (CANARY)" khi phiên đang chạy canary.
- **Nhiều phiên cùng lúc:** `LIVE_MAX_SESSIONS` (mặc định 1, như GĐ4: một camera). Công cụ phát lại đặt cao hơn.

## 2. Ngưỡng rollback

Chỉ số mỗi phiên bản, trên cửa sổ trượt `window_s = 900` s:

| chỉ số | định nghĩa |
|---|---|
| pass schema lần đầu | câu có gọi LLM mà lần thử 1 hợp lệ / câu có gọi LLM (lần 1 lỗi mạng không tính) |
| tỷ lệ lỗi | câu cần LLM nhưng phải fallback (hết retry, lỗi gọi API) hoặc ghép câu ném lỗi / câu cần LLM |
| p95 độ trễ frame | backend nhận frame → gửi xong tin keypoints |
| p95 độ trễ ghép câu | kết thúc câu → có câu (gồm mọi lần gọi LLM) |

Câu 1 gloss và câu trúng cache không gọi LLM nên không vào hai tỷ lệ đầu.

Canary bị rollback khi vi phạm **một** ngưỡng (giá trị trong `releases.toml`):

| ngưỡng | điều kiện vi phạm | cỡ mẫu tối thiểu mỗi bên |
|---|---|---|
| `first_pass` | pass lần đầu canary < stable − **10 điểm %** | 20 câu có gọi LLM |
| `latency_frame_p95` | p95 canary > stable × **1,30** **và** > stable + 20 ms **và** phần vượt lớn hơn sai số đo | 300 frame |
| `latency_sentence_p95` | như trên, cho độ trễ ghép câu | 20 câu |
| `error_rate` | tỷ lệ lỗi canary > **2 ×** max(stable, 2%) | 20 câu có gọi LLM |

Mọi ngưỡng còn cần **mỗi bên ít nhất 3 phiên**, để một phiên bất thường (ánh sáng xấu, người ký lạ) không tự quyết
định rollback. Ngưỡng nào chưa đủ mẫu thì hiện "chưa đủ mẫu" trên dashboard và không được gây rollback.

Ba điều kiện thêm so với yêu cầu, lý do:
- **Độ trễ: phải chênh hơn 20 ms.** Khi p95 nhỏ (vài chục ms), +30% chỉ là vài ms, nằm trong dao động đo (cùng tinh
  thần quy tắc chọn cấu hình GĐ4: chỉ coi là khác khi chênh lớn hơn sai số đo). Test:
  `test_rule_latency_p95_more_than_30_percent` (10 ms → 25 ms: +150% nhưng chỉ 15 ms, không rollback).
- **Độ trễ: phần vượt phải lớn hơn sai số đo** (`latency_confidence = 0.95`, đặt 0 để tắt). Thêm **sau khi** lần chạy
  A/A đầu tiên rollback nhầm 1/3 vòng (mục 6). Vòng đó canary có 2 069 frame, vượt xa cỡ mẫu tối thiểu 300, nhưng chỉ từ
  6 phiên. Frame trong một phiên không độc lập: một đợt CPU bận làm chậm cả chục frame liền. Vì vậy sai số được tính
  bằng bootstrap chọn lại **phiên**, và chỉ rollback khi cận dưới một phía 95% của phần vượt lớn hơn 0. Khi p95 vượt
  ngưỡng nhưng còn trong sai số đo, dashboard hiện "≈ vượt, nhưng trong sai số đo". Test:
  `test_latency_rule_ignores_excess_within_session_noise`.
- **Tỷ lệ lỗi: sàn 2%.** Stable 0% lỗi thì "gấp 2 lần" của 0 là 0, một câu lỗi của canary đã đủ rollback. Với sàn,
  canary phải > 4% mới tính.

Mỗi ngưỡng có test riêng trong `tests/test_release.py` (vừa vượt thì rollback, vừa dưới thì không, chưa đủ mẫu thì
không).

## 3. Rollback

- **Tự động:** kiểm tra mỗi giây. Vi phạm thì tắt canary ngay cho phiên mới, ghi một dòng JSON vào
  `logs/rollbacks.jsonl`: thời điểm, `kind: auto`, lý do (ngưỡng nào, giá trị hai bên, giới hạn), số giây từ lúc bật
  canary, số phiên canary, và **toàn bộ chỉ số hai bên** lúc rollback.
- **Thủ công:**
  - dòng lệnh: `python -m backend.release rollback --reason "…"`. Máy chủ đang chạy thì gọi API cục bộ (ghi kèm
    chỉ số hai bên). Máy chủ không chạy thì ghi thẳng file trạng thái, `kind: manual-offline`, không có chỉ số.
  - dashboard: nút **Rollback canary** (hỏi lý do) ở phần "Phát hành: stable và canary".
  - bật lại: `python -m backend.release resume --reason "…"` hoặc nút **Bật lại canary**. Số liệu canary cũ bị xóa.
  - xem: `python -m backend.release status`.
- **Trạng thái giữ qua lần khởi động:** `logs/release_state.json` lưu dấu vân tay của bộ canary. Khởi động lại máy
  chủ thì canary đã rollback vẫn tắt. Đổi bộ canary trong `releases.toml` (gói/prompt/schema khác) là canary mới, nên
  chạy lại.
- **An toàn của API:** `POST /api/release/rollback|resume` chỉ nhận `application/json` và Origin cục bộ. Trang web lạ
  không gửi được JSON tới máy chủ mà không qua preflight CORS, và máy chủ không bật CORS. Test:
  `test_release_post_requires_json_and_local_origin`.

## 4. Dashboard

Phần **Phát hành: stable và canary** trên `/monitor.html` (cập nhật mỗi 2 giây):
- phiên bản hai bên, trạng thái canary (đang chạy, % phiên mới, bao lâu / đã rollback), nút rollback;
- bảng bốn ngưỡng: giá trị stable và canary **cạnh nhau**, giới hạn của canary, cỡ mẫu (stable / canary / cần) kèm
  thanh tiến độ, trạng thái ✓ trong ngưỡng / ✗ vi phạm / ≈ vượt nhưng trong sai số đo / … chưa đủ mẫu;
- chỉ số khác hai bên: phiên, câu, retry, p50, gloss mỗi phiên, độ tin cậy gloss trung bình (chỉ hiển thị, không
  gây rollback);
- nhật ký rollback (tự động, thủ công, bật lại).

Ảnh chụp: mục 6.

## 5. Phát lại lưu lượng và kịch bản

`tools/replay_traffic.py`: nhiều phiên giả chạy song song. Mỗi phiên là một camera giả phát video QIPEDC qua
WebSocket như trình duyệt: frame thu nhỏ + JPEG đúng cấu hình live (1280×720 q90, 15 FPS), thời gian thật, bấm "kết
thúc câu" sau mỗi 2 video, gửi client_stats mỗi giây. Phiên ghi lại phiên bản router gán, gloss và câu nhận được.
Vì biết nhãn video, công cụ tính được độ đúng gloss theo phiên bản (máy chủ không có số này).

```powershell
# máy chủ thật (MediaPipe thật) cho phép 8 phiên, canary bật trong releases.toml:
$env:LIVE_MAX_SESSIONS=8; python -m backend.live
python -m tools.replay_traffic --parallel 8 --duration 120
```

`tools/canary_drills.py` chạy các kịch bản của thí nghiệm C:
- máy chủ live thật trong tiến trình (127.0.0.1, cổng ngẫu nhiên, 8 phiên song song), stable + canary dựng bằng
  `build_release` với **ngưỡng lấy từ `releases.toml`**, canary 10%, LLM mock;
- **keypoint tra sẵn**: MediaPipe thật chạy **một lần** cho mọi frame phát lại (`logs/replay_cache/`, không commit).
  Trong kịch bản, máy chủ tra keypoint theo nội dung frame. Lý do: MediaPipe không thuộc phiên bản (hai bên dùng
  chung), còn 8 phiên MediaPipe song song (~100 ms/frame) chiếm hết CPU và làm nhiễu số đo độ trễ. Phần còn lại của
  pipeline (giải mã JPEG, xác thực, cửa sổ, mô hình, gom câu, LLM, WebSocket) chạy thật;
- cache ghép câu tắt (`COMPOSE_CACHE_SIZE=0`), vì 30 video cho ít tổ hợp gloss, cache sẽ làm hầu hết câu không gọi LLM.

```powershell
python -m tools.canary_drills --rounds 3          # -> docs/gd6/drills.md, drills.json
python -m tools.canary_drills --only aa --rounds 1
python -m tools.canary_drills --rounds 3 --resume # chạy tiếp nếu bị ngắt giữa chừng
python -m tools.canary_aa_permute                 # tỷ lệ rollback nhầm bằng hoán vị -> docs/gd6/aa_permute.md
```

Bốn canary kém có chủ đích (chỉ đăng ký trong công cụ, không có trong bảng prompt/schema của máy chủ):
- **(a) gói mô hình train ít epoch:** LSTM train 1 epoch bằng hàm huấn luyện của `training/train.py`, cùng tham số
  cửa sổ trượt với stable, lưu ở `models/drills/` (không lẫn vào `models/recognizer`, không ghi báo cáo `docs/gd2`).
- **(b) prompt bỏ ví dụ:** prompt `v1-noex` = prompt v1 bỏ phần "Ví dụ". LLM mock không đọc prompt, nên kịch bản
  **mô phỏng hậu quả**: prompt không có ví dụ thì lần thử đầu sai định dạng với xác suất 40%. Đây là **giả định**, không
  phải số đo; với LLM thật cần chạy lại.
- **(c) schema sai:** schema `v2-drill-language` bắt thêm trường `language` mà prompt không yêu cầu (lỗi thường gặp khi
  đổi schema mà quên đổi prompt). Mọi lần thử đều sai, câu nào cũng fallback.
- **(d) độ trễ tăng giả lập:** mô hình nhận dạng của canary chậm thêm 80 ms mỗi lần suy luận.

## 6. Kết quả

Chạy ngày 2026-12-12, LLM **mock**, 8 phiên song song, canary 10%, mỗi kịch bản 3 vòng. Bảng từng vòng và chỉ số hai
bên: [drills.md](drills.md).

| kịch bản | mong đợi | rollback | từ lúc bật canary tới rollback, trung vị (min–max) | phiên bị ảnh hưởng (từng vòng) |
|---|---|---|---|---|
| A/A: canary giống hệt stable | không | **0/3** | – | – |
| (a) gói mô hình train 1 epoch | có | **0/3: không bắt được** | – | 4, 9, 16 (hết giờ 480 s) |
| (b) prompt bỏ ví dụ (giả định 40% lần thử đầu sai) | có | 3/3 | 150 s (145–191) | 9, 7, 9 |
| (c) schema sai | có | 3/3 | 131 s (128–195) | 8, 9, 5 |
| (d) chậm thêm 80 ms mỗi lần suy luận | có | 3/3 | 183 s (112–218) | 3, 3, 3 |

Sau mọi lần rollback, **0** phiên mới vào canary.

**Thời gian rollback do cỡ mẫu quyết định.** (b) và (c) rollback ngay khi canary đủ 20 câu gọi LLM, (d) ngay khi đủ 3
phiên. Ở (c) vòng 3, ngưỡng độ trễ ghép câu bắt trước (59 ms so với 8 ms, do câu nào cũng phải thử lại hết số lần).
Lưu lượng ít hơn thì phát hiện chậm hơn tương ứng: với một camera, canary 10% cần khoảng 30 phiên mới có 3 phiên canary.

### Rollback nhầm (A/A)

Quy tắc **ban đầu** (không có điều kiện sai số đo) rollback nhầm **1/3 vòng A/A**: p95 frame 179 so với 136 ms, giới hạn
176. Lần chạy đó dừng sau 3 vòng A/A, quy tắc được sửa như mục 2, rồi chạy lại cả 15 vòng (bảng trên).

Ba vòng là quá ít để ước lượng tỷ lệ này, nên có thêm phép đo bằng hoán vị ([aa_permute.md](aa_permute.md)): lấy lưu
lượng A/A đã ghi, gán nhãn canary ngẫu nhiên cho 10% số phiên nhiều lần, rồi chạy lại ngưỡng độ trễ frame theo thời gian.

| quy tắc (tối thiểu 3 phiên) | rollback nhầm (A/A, 360 s) | bắt đúng khi canary chậm ×1,5 | ×2 |
|---|---|---|---|
| ban đầu: chỉ so hai p95 | **9,6%** | 99,6% | 99,8% |
| hiện tại: thêm điều kiện sai số đo, tin cậy 95% | **0,6%** | 86,1% | 99,5% |

Cái giá là bắt chậm hơn hoặc bỏ sót khi canary chỉ chậm vừa quá 30%: với ×1,3 (đúng bằng ngưỡng) tỷ lệ rollback còn 35%
trong 6 phút. Giới hạn của phép đo: 4 bản ghi trên một máy, các đoạn chồng nhau một nửa, chỉ xét ngưỡng độ trễ frame,
kiểm tra mỗi 5 s thay vì mỗi giây (tỷ lệ thật có thể cao hơn chút).

### Kịch bản (a): mô hình nhận dạng kém lọt qua mọi ngưỡng

Gói train 1 epoch chỉ nhận đúng 7–12% gloss (stable 97–99%), nhưng không vi phạm ngưỡng nào. Ba ngưỡng đo schema, độ trễ
và lỗi, không đo chất lượng nhận dạng. Mô hình kém gần như không ra gloss, nên cũng không có câu nào gọi LLM: hai ngưỡng
`first_pass` và `error_rate` mãi ở trạng thái "chưa đủ mẫu". Độ tin cậy gloss trung bình (0,86–0,90 so với 0,87) cũng
không lộ ra, vì chỉ tính trên gloss đã vượt ngưỡng tin cậy.

Máy chủ có một tín hiệu không cần nhãn: **số gloss trên mỗi frame** của canary so với stable.

| | tỷ lệ canary / stable (số gloss mỗi frame) |
|---|---|
| (a) mô hình kém | 0,07–0,13 |
| A/A, (b), (c), (d) | 0,96–1,49 |

**Đề xuất (chưa làm, chờ duyệt):** thêm ngưỡng thứ tư, rollback khi tỷ lệ này dưới 0,5. Hạn chế: chỉ bắt được mô hình
**im lặng**. Mô hình ra đủ gloss nhưng **sai** thì vẫn lọt, phải chặn trước khi phát hành bằng đánh giá trên tập test tách
người ký.

### Ảnh chụp dashboard

Canary có schema sai, đang chạy (chưa đủ mẫu) và sau khi tự rollback:

![Canary đang chạy, chưa đủ mẫu](dashboard_canary_running.png)

![Sau rollback tự động](dashboard_rollback.png)

## 7. Giới hạn

- Kết quả kịch bản là với **LLM mock**. Ngưỡng pass lần đầu và tỷ lệ lỗi cần đo lại A/A với LLM thật: LLM thật có
  dao động, nên tỷ lệ rollback nhầm có thể cao hơn nhiều. Tính thử: nếu cả hai bên đều lỗi 2%, chỉ cần 1 lỗi trong 20
  câu (5%) đã vượt giới hạn 4%, xác suất 33% ở một lần xét. Trước khi bật canary với LLM thật cần tăng `min_llm_sentences`
  (ví dụ 100: xác suất còn khoảng 5%) và chạy lại A/A.
- Ngưỡng không bắt được **mô hình nhận dạng kém** nếu nó không làm hỏng ghép câu hay độ trễ (xem kết quả (a)).
- Lưu lượng phát lại dùng 30 video tham chiếu QIPEDC, cũng là dữ liệu huấn luyện của gói stable: độ đúng gloss của
  stable trên replay cao hơn thực tế.
