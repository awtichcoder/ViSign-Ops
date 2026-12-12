# GĐ6: tỷ lệ rollback nhầm của ngưỡng độ trễ frame (hoán vị nhãn trên lưu lượng A/A)

Sinh bởi `python -m tools.canary_aa_permute`. 4 bản ghi A/A, 7 đoạn 360 s (chồng nhau một nửa), 150 lần gán nhãn canary ngẫu nhiên 10% mỗi đoạn, kiểm tra mỗi 5 s.

Ô = tỷ lệ lần chạy bị rollback. Cột ×1 là A/A (**rollback nhầm**, cần thấp); cột ×k là độ trễ canary nhân k (**bắt đúng**, cần cao khi k lớn hơn hẳn 1,3).

| quy tắc | phiên tối thiểu | ×1 | ×1.3 | ×1.5 | ×2 | ×3 |
|---|---|---|---|---|---|---|
| gốc (chỉ so hai p95) | 3 | 9.6% | 89.3% | 99.6% | 99.8% | 99.8% |
| gốc (chỉ so hai p95) | 5 | 5.1% | 76.2% | 94.7% | 96.3% | 96.3% |
| vượt hơn sai số đo, tin cậy 90% | 3 | 0.9% | 47.2% | 91.0% | 99.8% | 99.8% |
| vượt hơn sai số đo, tin cậy 90% | 5 | 0.6% | 33.0% | 77.8% | 96.2% | 96.3% |
| vượt hơn sai số đo, tin cậy 95% | 3 | 0.6% | 34.8% | 86.1% | 99.5% | 99.8% |
| vượt hơn sai số đo, tin cậy 95% | 5 | 0.5% | 23.8% | 70.0% | 95.4% | 96.3% |
| vượt hơn sai số đo, tin cậy 99% | 3 | 0.4% | 21.8% | 74.4% | 98.7% | 99.8% |
| vượt hơn sai số đo, tin cậy 99% | 5 | 0.0% | 12.8% | 55.0% | 93.6% | 96.3% |
