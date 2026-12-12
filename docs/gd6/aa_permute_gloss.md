# GĐ6: ngưỡng số gloss mỗi frame, rollback nhầm và bắt đúng (hoán vị nhãn trên lưu lượng A/A)

Sinh bởi `python -m tools.canary_aa_permute --gloss`. 2 bản ghi A/A, đoạn 360 s chồng nhau một nửa, 1000 lần gán nhãn canary ngẫu nhiên 10% mỗi đoạn, kiểm tra mỗi 5 s, tối thiểu 3 phiên và 1500 frame mỗi bên.

Ô = tỷ lệ lần chạy bị rollback. Cột 100% là A/A (**rollback nhầm**). Các cột khác: canary chỉ ra được từng ấy phần trăm số gloss (bỏ ngẫu nhiên phần còn lại). Một số lần gán không đủ 3 phiên canary trong đoạn nên không thể rollback.

| ngưỡng (so với stable) | canary ra 100% gloss | canary ra 70% gloss | canary ra 50% gloss | canary ra 30% gloss | canary ra 10% gloss |
|---|---|---|---|---|---|
| < 0.3 lần | 0.0% | 0.0% | 1.7% | 61.0% | 87.5% |
| < 0.5 lần (đang dùng) | 0.0% | 1.7% | 61.2% | 87.5% | 87.6% |
| < 0.7 lần | 0.0% | 60.6% | 87.4% | 87.6% | 87.6% |
