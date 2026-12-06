# GĐ2: huấn luyện và đánh giá mô hình nhận dạng gloss

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r training\requirements.txt

python -m training.train                 # LSTM + Transformer, lưu gói vào models/recognizer/
python -m training.latency --apply       # chọn stride/N/ngưỡng theo độ trễ, ghi vào bundle.json
python -m data_collection.attempts       # tỷ lệ mẫu bị loại sau buổi quay (ngưỡng thấy tay 40%)
python -m training.latency --bundle <gói> --signer S03   # đo độ trễ THẬT trên người ký không có trong train
```

## Dữ liệu và cách chia

`train.py` chọn cách chia theo dữ liệu đang có:

| chế độ | khi nào | train | val | test người lạ |
|---|---|---|---|---|
| `signer` | ≥ 2 người ký tự quay | người ký còn lại | người ký giữ lại (`--val-signer`) | 30 video QIPEDC |
| `one_signer` | 1 người ký | người đó | 30 video QIPEDC | — |
| `bootstrap` | chưa có mẫu tự quay | 30 video QIPEDC + tăng cường | cùng 30 video, tăng cường seed khác | — |

**`bootstrap` chỉ là kiểm thử kỹ thuật.** Mỗi gloss chỉ có một video, nên val gần như trùng train.
Kết quả ~100% ở chế độ này không nói gì về độ chính xác thật. VOYA_VSL không được dùng: 1001 mẫu
mỗi lớp là bản sao của một video cộng nhiễu (xem `docs/data_sources.md`), nên chia ngẫu nhiên sẽ rò rỉ.

## Cửa sổ huấn luyện
- Cửa sổ dương: một đoạn 2.67 s (80 frame) chứa đoạn ký. Đoạn này có co giãn tốc độ 0.8–1.25, cắt
  tối đa 10% ở hai đầu, rồi được tăng cường hình học (xoay, co giãn, dịch, đổi cỡ tay, nhiễu, mất tay).
- Lớp `_blank` (~12%): cửa sổ nghỉ hoặc chuyển tiếp, chồng lên đoạn ký ≤ 20%. Lớp này dạy mô hình im lặng
  giữa các từ, để cổng ổn định không phát gloss lung tung.
- Đặc trưng: 98 điểm × 3 = 294 chiều. Gốc tọa độ là trung điểm hai vai, đơn vị là bề rộng vai.

## Mô hình
| | LSTM | Transformer |
|---|---|---|
| cấu trúc | BiLSTM 2 lớp, d=128, gộp mean+max | 3 lớp encoder, d=128, 4 head, token CLS |
| ưu điểm | ổn định khi dữ liệu ít | nhìn toàn cửa sổ, song song hóa tốt |

Huấn luyện bằng AdamW + OneCycle, label smoothing 0.1. Checkpoint được giữ theo macro-F1 cao nhất trên val.

## Gói mô hình (đơn vị triển khai cho canary ở GĐ6)
`models/recognizer/<arch>-voc<v>-<mode>-<thời điểm>/` gồm `model.pt` và `bundle.json`. `bundle.json`
chứa nhãn, phiên bản từ điển, số frame, tham số cửa sổ trượt (`stream`), lịch sử huấn luyện và chỉ số.
`load_bundle` từ chối gói lệch số frame hoặc số chiều đặc trưng, và báo cần huấn luyện lại.

## Nhận dạng trực tuyến (`backend/recognition/online.py`)
Bộ đệm keypoint chạy suy luận mỗi `stride_ms` trên 2.67 s gần nhất. `StabilityGate` chỉ phát gloss khi:
- cùng một lớp (không phải blank) đạt xác suất ≥ `threshold` trong `n_stable` cửa sổ liên tiếp; hoặc
- một cửa sổ đạt ≥ `early_threshold` (chấp nhận sớm).

Sau khi phát, gloss đó không phát lại cho tới khi gặp blank hoặc phát một gloss khác. Đầu ra đi qua `GlossValidator`
(Pydantic `GlossPrediction`); kết quả bị loại được đếm theo loại lỗi và ghi qua `ValidationLogger` (JSON lines) nếu có truyền logger.

Kết quả: [docs/gd2/README.md](../docs/gd2/README.md).
