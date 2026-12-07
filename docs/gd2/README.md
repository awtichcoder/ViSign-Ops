# Kết quả GĐ2: nhận dạng gloss

Ngày 06/12/2026. Gói mô hình: `lstm-voc3-bootstrap-20261206-1930`, `transformer-voc3-bootstrap-20261206-1930`.
Máy đo: Intel i9-13900H, chỉ CPU, không GPU.

> **Cập nhật GĐ4 (07/12/2026):** có thêm gói `…-20261207-1249` (tăng cường FPS 8–15) và `…-20261207-1328`
> (FPS 8–15 + nhiễu MediaPipe đo được). Live dùng gói mới nhất (`…-1328`). `stress.md` đã chạy lại với cả 6 gói
> và thêm cột nhiễu MediaPipe thật: xem [docs/gd4/README.md](../gd4/README.md) §5. Số liệu bên dưới vẫn của gói
> `…-1930`; mọi lựa chọn vẫn TẠM THỜI.

> ## ⚠ Đây là kiểm thử pipeline, CHƯA phải độ chính xác thật
> Chưa có mẫu tự quay, nên cả hai mô hình chỉ được huấn luyện trên **30 video tham chiếu QIPEDC, mỗi từ
> đúng 1 video của 1 người ký**. Tập val lấy từ chính 30 video đó, chỉ khác phép tăng cường (chế độ `bootstrap`).
> - **Val 100%** chỉ cho biết mô hình học thuộc được 30 video. Nó không đo được khả năng nhận dạng người khác.
> - **Bài chịu nhiễu** (mục 2) và **độ trễ mô phỏng** (mục 4) cũng chạy trên các video mô hình đã thấy.
>   Chúng chỉ chứng minh pipeline chạy đúng: dữ liệu → đặc trưng → mô hình → cổng ổn định → validator.
> - VOYA_VSL không thay được dữ liệu tự quay: 1001 mẫu mỗi lớp là bản sao của 1 video (`docs/data_sources.md`).
>
> Số liệu thật chỉ có sau khi quay **≥ 2 người ký**. Khi đó `python -m training.train` tự chuyển sang chế độ
> `signer`: val là người ký được giữ lại, test là QIPEDC (người lạ).

## Các quyết định TẠM THỜI (chạy lại khi có dữ liệu tự quay + tập test chia theo người)

| quyết định | giá trị tạm thời | căn cứ hiện tại (yếu) | cách chạy lại |
|---|---|---|---|
| kiến trúc mặc định | **LSTM** | 0 lần phát nhầm trên luồng mô phỏng, Transformer 2 lần (mục 4) | `training.train` rồi `training.stress` và `training.latency --signer …` |
| số cửa sổ ổn định N | **2** | N = 1 luôn có phát nhầm (mục 4) | `training.latency --signer <người lạ>` (bỏ `--stride-ms/--n-stable` để dò lại) |
| stride | **167 ms** (5 frame) | cận trên độ trễ ≈ 0.45 s, CPU suy luận ≤ 10% | như trên |
| ngưỡng tin cậy | LSTM **0.8**; Transformer **0.8**, chấp nhận sớm 0.9 | trên video đã thấy, mọi ngưỡng gần như bằng nhau | như trên, với `--apply` để ghi vào `bundle.json` |

Các giá trị này đang được ghi trong `stream` của `bundle.json` từng gói. Backend đọc từ đó, không hard-code,
nên chạy lại chỉ cần `--apply`.

## 1. So sánh LSTM và Transformer

| | LSTM | Transformer |
|---|---|---|
| tham số | 714.731 | 472.939 |
| thời gian train (30 epoch, CPU) | 354 s | 618 s |
| val đạt 100% lần đầu / ổn định từ epoch | 15 / 19 | 14 / 16 |
| val accuracy, macro-F1 | 100%, 100% | 100%, 100% |
| acc nhóm số đếm, nhóm từ thường | 100%, 100% | 100%, 100% |
| blank đúng | 100% | 100% |
| suy luận 1 cửa sổ (2 luồng CPU) | 2.4–12 ms | 1.5–7 ms |

Khoảng thời gian suy luận phụ thuộc chế độ điện năng của máy (xem mục 4).

## 2. Bài chịu nhiễu (`training/stress.py`)

Val đã bão hòa ở 100%, nên bài này tăng cường mạnh dần để so độ bền giữa hai kiến trúc. Mức 1× là mức
lúc huấn luyện: xoay 12°, co giãn 12%, dịch 0.1 bề rộng vai, cỡ tay 12%, nhiễu 0.01, mất tay ≤ 8 frame.

| kiến trúc | nhóm | 1× | 1.5× | 2× | 2.5× |
|---|---|---|---|---|---|
| LSTM | chung | 100% | 99.9% | 99.9% | 99.5% |
| LSTM | số đếm | 100% | 99.8% | 100% | 99.8% |
| LSTM | từ thường | 100% | 100% | 99.9% | 99.3% |
| Transformer | chung | 100% | 100% | 99.9% | 99.9% |
| Transformer | số đếm | 100% | 100% | 99.8% | 100% |
| Transformer | từ thường | 100% | 100% | 100% | 99.9% |

Hai kiến trúc **ngang nhau**: lỗi chỉ 1–3 cửa sổ trên 1.200, nằm trong mức dao động ngẫu nhiên.

> Lần train trước (checkpoint 1852) có lỗi: chỉ giữ trọng số khi F1 *lớn hơn hẳn*, nên lưu lại epoch
> 14–15, lúc chưa ổn định. Khi đó ở mức 2.5×, LSTM đạt 94.8% và Transformer 97.8%. Sau khi sửa (hòa thì giữ
> epoch muộn hơn), cả hai đều ≥ 99.5%. Khoảng cách trước đây là do lỗi, không phải do kiến trúc.

## 3. Cặp cần theo dõi: bố ↔ hiểu (DTW 0.78), em trai ↔ hiểu (DTW 1.08)

Tỷ lệ cửa sổ của từ bên trái bị đoán thành từ bên phải:

| cặp | LSTM val | Transformer val | cả hai, chịu nhiễu tới 2.5× |
|---|---|---|---|
| bố → hiểu | 0.0% (n=40) | 0.0% (n=40) | 0.0% |
| hiểu → bố | 0.0% | 0.0% | 0.0% |
| em trai → hiểu | 0.0% | 0.0% | 0.0% |
| hiểu → em trai | 0.0% | 0.0% | 0.0% |

Kết quả 0% này đo trên video đã thấy nên chưa nói được gì. `evaluate.py` luôn tính riêng các cặp này
(`watch_pairs`), nên lần train với dữ liệu tự quay sẽ có số thật.

## 4. Độ trễ: kết thúc ký → ra gloss

### 4.1 Mô phỏng (đã chạy, chỉ kiểm thử pipeline)

Cách dựng luồng (`training/latency.py`):
- Nối 30 clip × 3 lượt (319 s) thành một luồng liên tục, có biến đổi hình học.
- Đưa từng frame qua `OnlineRecognizer`, giống hệt lúc chạy live.

Độ trễ = thời điểm phát gloss − thời điểm tay dừng + thời gian xử lý (MediaPipe 1 frame + đặc trưng + suy luận).

Kết quả với stride 167 ms và N = 2:

| gói | ngưỡng | sớm | p50 | p95 | max | phát hiện | chính xác | phát nhầm |
|---|---|---|---|---|---|---|---|---|
| **LSTM** | 0.8 | — | −482 ms | −81 ms | 185 ms | 100% | 100% | **0** |
| Transformer | 0.8 | 0.9 | −924 ms | −536 ms | 10 ms | 98.9% | 97.8% | 2 |

Ảnh hưởng của N, ở stride 167 ms và ngưỡng 0.8:

| N | phát nhầm (Transformer) | phát nhầm (LSTM) | p95 LSTM |
|---|---|---|---|
| 1 | 5 | 0 | −248 ms |
| 2 | 2 | 0 | −81 ms |
| 3 | 1 | 0 | +119 ms |

Ngưỡng thấp làm Transformer phát nhầm nhiều hơn: 12 lần ở 0.5–0.6, 7 lần ở 0.7, 2 lần ở 0.8. LSTM giữ 0 lần ở mọi ngưỡng.
Bảng đầy đủ ở `latency_lstm.md` và `latency_transformer.md`.

**Vì sao độ trễ ÂM:** mô hình đã thuộc các video này, nên nhận ra từ khi tay chưa dừng hẳn. Vì vậy con số
mô phỏng lạc quan. Con số đáng tin hơn là **cận trên thiết kế**: giả sử mô hình chỉ nhận ra khi cửa sổ đã chứa
trọn đoạn ký, độ trễ ≤ N × stride + xử lý.

| | máy ở trạng thái nhanh | máy ở trạng thái chậm (tiết kiệm điện) |
|---|---|---|
| MediaPipe 1 frame (640×480) | 26 ms | 98–103 ms |
| cận trên = 2 × 167 + xử lý | ≈ 0.36 s | ≈ 0.45 s |

Cả hai đều dưới ngân sách 1.5 s, nhưng **chưa phải số đo thật**.

### 4.2 Độ trễ thật (làm sau buổi quay đầu tiên)

Đo từ lúc tay dừng đến lúc ra gloss, trên mẫu của **người không có trong tập huấn luyện**:
```powershell
python -m training.train --val-signer S03          # S03 được giữ lại, không vào train
python -m training.latency --bundle models\recognizer\<gói mới> --signer S03
```
- Chế độ `--signer` không tăng cường dữ liệu, mỗi mẫu chỉ chạy một lần, và ghi ra `latency_<arch>_real.md`.
- Lệnh **từ chối chạy** nếu S03 có trong `training.train_signers` của gói.
- Buổi quay đầu tiên cần **≥ 2 người**. Nếu chỉ có 1 người thì chưa có người lạ để đo.

Nếu p95 thật vượt 1.5 s, thử theo thứ tự:
1. Bật chấp nhận sớm ở 0.9–0.95: phát ngay khi một cửa sổ rất chắc.
2. Giảm stride xuống 100 ms: cận trên giảm khoảng 130 ms, CPU suy luận vẫn ≤ 17%.
3. Giảm N xuống 1 kèm ngưỡng cao (≥ 0.8).

## 5. Rủi ro, việc tiếp theo
- **MediaPipe trên CPU mất 26–103 ms/frame** tùy chế độ điện năng, ở mức chậm chỉ còn khoảng 10 FPS. Đã quyết
  định GĐ4 chạy MediaPipe trên trình duyệt, sau khi qua bài kiểm tra so khớp với bản Python (`docs/gd4_notes.md`).
- **PyTorch mặc định dùng 14 luồng**, làm LSTM chậm 10 lần với lô 1 cửa sổ (31 ms so với 2.6 ms). Đã thêm
  `configure_inference_threads()` (2 luồng); backend phải gọi hàm này khi khởi động.
- **Tỷ lệ mẫu bị loại theo ngưỡng thấy tay 40%**: chạy `python -m data_collection.attempts --md` sau buổi quay
  đầu tiên, để quyết định giữ hay chỉnh ngưỡng.

## 6. Chạy lại toàn bộ
```powershell
python -m training.train                 # ~16 phút trên CPU, ra cả hai gói
python -m training.stress
python -m training.latency --bundle models\recognizer\<gói> --stride-ms 167 --n-stable 2 --apply
```
