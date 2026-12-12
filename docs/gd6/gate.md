# Cổng phát hành: kết quả trên các kịch bản

Sinh tự động (2026-12-12), LLM **mock**. Mỗi canary được chấm bằng `tools.release_gate`, rồi máy chủ live được dựng với cổng BẬT và router đặt **100%** phiên vào canary trong 25 s: nếu cổng không chặn thì mọi phiên đều là canary.

Điều kiện: accuracy và macro-F1 không thấp hơn stable quá 2 điểm %; gloss phát nhầm trên 100 từ không cao hơn stable; prompt/schema mới thì pass schema lần đầu trên bộ chuỗi cố định không thấp hơn stable. Ô = canary / stable.

| canary | accuracy | macro-F1 | phát nhầm / 100 từ | pass schema lần đầu | cổng | phiên vào canary / tổng (router 100%) |
|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable | 100.0% / 100.0% | 100.0% / 100.0% | 0.0 / 0.0 | – | đạt | 8 / 8 |
| (a) gói mô hình train 1 epoch | 60.2% / 100.0% ✗ | 55.0% / 100.0% ✗ | 0.0 / 0.0 | – | **CHẶN** | 0 / 8 |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | 100.0% / 100.0% | 100.0% / 100.0% | 0.0 / 0.0 | 63.0% / 100.0% ✗ | **CHẶN** | 0 / 8 |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 100.0% / 100.0% | 100.0% / 100.0% | 0.0 / 0.0 | 0.0% / 100.0% ✗ | **CHẶN** | 0 / 8 |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 100.0% / 100.0% | 100.0% / 100.0% | 0.0 / 0.0 | – | đạt | 8 / 8 |

Số mẫu test theo nguồn: qipedc 30, self_test 0. Nguồn 0 mẫu thì bỏ qua.
