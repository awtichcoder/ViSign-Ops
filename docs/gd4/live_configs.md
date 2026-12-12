# GĐ4: chọn cấu hình frame cho pipeline live (tiêu chí lần 2)

Sinh tự động bởi `python -m tools.live_configs`. So với cấu hình gốc **1280×720 không nén** (cách trích dữ liệu huấn luyện; MediaPipe p50 93 ms), 10 video QIPEDC, 1066 frame, gói `lstm-voc3-bootstrap-20261207-1328`, `transformer-voc3-bootstrap-20261207-1328`.

Tiêu chí (sửa 2026-12-07 sau khi lần 1 trượt hết, lý do: docs/gd4/README.md; lần 1: `live_configs_v1.md`):
- **chính, mức gloss** (ngưỡng cũ): cùng dự đoán ≥ 95% cửa sổ, chuỗi gloss giống hệt ≥ 9/10 video, mọi gói;
- **keypoint**: p95 tay ≤ 1.2 × mức nền = 1.2 × 0.1339 = **0.1607** (mức nền: JPEG chất lượng 95, cùng độ phân giải 0.1339, dịch ảnh 1 pixel theo chiều ngang 0.1288).
- chọn (sửa 2026-12-11): chỉ coi là **nhanh hơn khi chênh lệch lớn hơn sai số đo** (nửa khoảng tin cậy 95% bootstrap theo video của hiệu p50 giải mã + MediaPipe); các cấu hình đạt mà không chậm hơn cấu hình nhanh nhất quá sai số đo coi là nhanh như nhau, trong đó chọn biên an toàn gloss lớn nhất, rồi JPEG chất lượng cao hơn.

MediaPipe 1.3.0 không có `model_complexity` (Tasks API, một biến thể model), nên chỉ thử độ phân giải và JPEG.

| cấu hình | JPEG KB | giải mã + MediaPipe p50 ms | MediaPipe p50 ms | giải mã ms | p95 tay | TB tay | tay khuất lệch | cùng dự đoán (mỗi gói) | chuỗi gloss giống (mỗi gói) | p95 tay ≤ ngưỡng | đạt (mới) | đạt (cũ) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **1280x720_q90** | 44 | 103.3 | 94.8 | 8.3 | 0.1499 | 0.0212 | 4.3% | lstm 99% · transformer 99% | lstm 10/10 · transformer 10/10 | ✅ | ✅ | ❌ |
| 1280x720_q80 | 34 | 102.5 | 94.5 | 8.1 | 0.1661 | 0.0261 | 6.8% | lstm 99% · transformer 98% | lstm 10/10 · transformer 10/10 | ❌ | ❌ | ❌ |
| 1280x720_q70 | 29 | 101.2 | 93.6 | 7.4 | 0.1257 | 0.0271 | 7.3% | lstm 99% · transformer 96% | lstm 9/10 · transformer 10/10 | ✅ | ✅ | ❌ |
| 640x360_raw |  | 92.8 | 92.8 | 0.0 | 0.1666 | 0.0284 | 7.1% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q90 | 16 | 96.0 | 94.2 | 1.7 | 0.1676 | 0.0328 | 6.5% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q80 | 12 | 96.4 | 94.7 | 1.7 | 0.1723 | 0.0382 | 7.9% | lstm 99% · transformer 97% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 640x360_q70 | 10 | 95.4 | 93.7 | 1.6 | 0.1893 | 0.0376 | 12.4% | lstm 100% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_raw |  | 94.6 | 94.6 | 0.0 | 0.1820 | 0.0369 | 9.2% | lstm 98% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q90 | 10 | 94.3 | 93.2 | 1.1 | 0.1779 | 0.0384 | 10.7% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q80 | 7 | 94.2 | 93.2 | 1.0 | 0.2019 | 0.0420 | 16.2% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |
| 480x270_q70 | 6 | 93.1 | 92.0 | 1.0 | 0.2234 | 0.0414 | 19.1% | lstm 99% · transformer 89% | lstm 10/10 · transformer 9/10 | ❌ | ❌ | ❌ |

So với cấu hình đạt nhanh nhất (`1280x720_q70`):

| cấu hình | chậm hơn (ms, p50) | sai số đo (ms) | coi là chậm hơn |
|---|---|---|---|
| 1280x720_q90 | 2.08 | 3.86 | không |
| 1280x720_q70 | 0.00 | 0.00 | không |

**Chọn:** `1280x720_q90` (nhanh như nhau trong sai số đo: `1280x720_q90`, `1280x720_q70`; chọn biên an toàn gloss lớn nhất).
