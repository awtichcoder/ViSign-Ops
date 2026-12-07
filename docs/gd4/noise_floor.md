# GĐ4: mức nền nhiễu của MediaPipe

Sinh tự động bởi `python -m tools.noise_floor`. 10 video QIPEDC, 1066 frame. Cùng frame gốc 1280×720 không nén so với chính nó sau một thay đổi không nhìn thấy được. Sai số trong không gian đặc trưng (đã chuẩn hóa theo vai), đơn vị = **bề rộng vai**, khoảng cách 3D mỗi điểm. p95 tay: p95 từng video, lấy video lớn nhất, tay lớn hơn (giống bài so khớp).

| phép thử | p95 tay | TB tay | p50 / p95 / p99 điểm tay (gộp) | p95 x,y | tỷ lệ lệch cả bàn tay | frame "nhảy" (TB > 0.1) | tay khuất lệch |
|---|---|---|---|---|---|---|---|
| JPEG chất lượng 95, cùng độ phân giải | 0.1339 | 0.0192 | 0.0056 / 0.0635 / 0.1640 | 0.0545 | 63% | 2.3% | 5.7% |
| dịch ảnh 1 pixel theo chiều ngang | 0.1288 | 0.0161 | 0.0056 / 0.0555 / 0.1353 | 0.0475 | 65% | 1.6% | 7.5% |

**Mức nền = 0.1339** (lớn hơn trong hai phép thử). Tiêu chí keypoint mới: p95 tay ≤ 1.2 × mức nền = **0.1607**.

## Cấu trúc sai số (độ lệch chuẩn x / y / z, bề rộng vai)

| phép thử | lệch cả bàn tay, frame thường | lệch từng điểm, frame thường | frame nhảy: lệch cả bàn tay p50 / p95 | frame nhảy: lệch từng điểm |
|---|---|---|---|---|
| jpeg95 | 0.0054 / 0.0150 / 0.0089 | 0.0070 / 0.0127 / 0.0046 | 0.121 / 0.141 | 0.0223 / 0.0774 / 0.0198 |
| shift1px | 0.0061 / 0.0143 / 0.0084 | 0.0068 / 0.0114 / 0.0042 | 0.114 / 0.147 | 0.0219 / 0.0739 / 0.0197 |

## Nhiễu giả lập trong augmentation / bài chịu nhiễu so với nhiễu thật

Độ dời mỗi điểm tay (3D, bề rộng vai) so với cửa sổ chưa tăng cường, gộp mọi điểm tay của 400 cửa sổ dương tập val (frame mất tay không tính). *Toàn phần* gồm xoay/co giãn/dịch/cỡ tay (giống nhau cho cả cửa sổ, mô phỏng khác người ký). *Riêng từng frame* chỉ gồm phần đổi theo từng frame, tức phần so được với dao động của MediaPipe. Hàng đầu là nhiễu thật (JPEG 95, gộp cùng cách).

| mức | toàn phần p50 / p95 / p99 | riêng từng frame p50 / p95 / p99 |
|---|---|---|
| **MediaPipe thật (JPEG 95)** | | **0.006 / 0.063 / 0.164** |
| 1× | 0.129 / 0.355 / 0.451 | 0.015 / 0.028 / 0.034 |
| 1.5× | 0.187 / 0.487 / 0.661 | 0.023 / 0.042 / 0.051 |
| 2× | 0.261 / 0.720 / 0.910 | 0.031 / 0.056 / 0.067 |
| 2.5× | 0.320 / 0.882 / 1.121 | 0.038 / 0.070 / 0.084 |
| 1× + nhiễu thật 1× | 0.138 / 0.362 / 0.430 | 0.026 / 0.053 / 0.118 |
| 1× + nhiễu thật 2× | 0.139 / 0.340 / 0.434 | 0.044 / 0.099 / 0.194 |
