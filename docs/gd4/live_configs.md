# GĐ4: chọn cấu hình frame cho pipeline live (tiêu chí lần 2)

Sinh tự động bởi `python -m tools.live_configs`. So với cấu hình gốc **1280×720 không nén** (cách trích dữ liệu huấn luyện; MediaPipe p50 94 ms), 10 video QIPEDC, 1066 frame, gói `lstm-voc3-bootstrap-20261207-1328`, `transformer-voc3-bootstrap-20261207-1328`.

Tiêu chí (sửa 2026-12-07 sau khi lần 1 trượt hết, lý do: docs/gd4/README.md; lần 1: `live_configs_v1.md`):
- **chính, mức gloss** (ngưỡng cũ): cùng dự đoán ≥ 95% cửa sổ, chuỗi gloss giống hệt ≥ 9/10 video, mọi gói;
- **keypoint**: p95 tay ≤ 1.2 × mức nền = 1.2 × 0.1339 = **0.1607** (mức nền: JPEG chất lượng 95, cùng độ phân giải 0.1339, dịch ảnh 1 pixel theo chiều ngang 0.1288).
- chọn cấu hình **nhanh nhất** (p50 giải mã + MediaPipe mỗi frame) đạt cả hai.

MediaPipe 1.3.0 không có `model_complexity` (Tasks API, một biến thể model), nên chỉ thử độ phân giải và JPEG.

| cấu hình | JPEG KB | giải mã + MediaPipe p50 ms | MediaPipe p50 ms | giải mã ms | p95 tay | TB tay | tay khuất lệch | cùng dự đoán (mỗi gói) | chuỗi gloss giống (mỗi gói) | p95 tay ≤ ngưỡng | đạt (mới) | đạt (cũ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1280x720_q90 | 44 | 104.4 | 96.5 | 7.9 | 0.1499 | 0.0212 | 4.3% | lstm 99% · transformer 99% | lstm 10/10 · transformer 10/10 | ✅ | ✅ | ❌ |
| 1280x720_q80 | 34 | 103.8 | 96.6 | 7.5 | 0.1661 | 0.0261 | 6.8% | lstm 99% · transformer 98% | lstm 10/10 · transformer 10/10 | ❌ | ❌ | ❌ |
| **1280x720_q70** | 29 | 103.3 | 96.2 | 7.2 | 0.1257 | 0.0271 | 7.3% | lstm 99% · transformer 96% | lstm 9/10 · transformer 10/10 | ✅ | ✅ | ❌ |
| 640x360_raw |  | 99.0 | 99.0 | 0.0 | 0.1666 | 0.0284 | 7.1% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q90 | 16 | 99.9 | 98.0 | 1.7 | 0.1676 | 0.0328 | 6.5% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q80 | 12 | 99.7 | 97.9 | 1.7 | 0.1723 | 0.0382 | 7.9% | lstm 99% · transformer 97% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q70 | 10 | 99.1 | 97.2 | 1.6 | 0.1893 | 0.0376 | 12.4% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_raw |  | 96.6 | 96.6 | 0.0 | 0.1820 | 0.0369 | 9.2% | lstm 98% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q90 | 10 | 99.9 | 98.7 | 1.1 | 0.1779 | 0.0384 | 10.7% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q80 | 7 | 100.3 | 99.0 | 1.0 | 0.2019 | 0.0420 | 16.2% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q70 | 6 | 99.8 | 98.7 | 1.0 | 0.2234 | 0.0414 | 19.1% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |

**Chọn:** `1280x720_q70` (nhanh nhất trong các cấu hình đạt tiêu chí mới).
