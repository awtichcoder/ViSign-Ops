# GĐ6: kịch bản canary và rollback (thí nghiệm C)

Sinh tự động bởi `python -m tools.canary_drills --rounds 3` (2026-12-12). LLM **mock**. Máy chủ live thật (127.0.0.1), 8 phiên song song phát video QIPEDC (30 video, 8 video/phiên, 15 FPS, JPEG q90), canary 10% chia theo phiên. Ngưỡng rollback lấy từ `backend/resources/releases.toml`:

- pass schema lần đầu thấp hơn > 10 điểm %; p95 độ trễ (frame hoặc ghép câu) cao hơn > 30% và > 20 ms, và phần vượt lớn hơn sai số đo (bootstrap theo phiên, tin cậy 95%); tỷ lệ lỗi cao hơn > 2 lần (sàn 2%);
- cỡ mẫu tối thiểu mỗi bên: 3 phiên, 20 câu có gọi LLM, 300 frame, 20 câu (độ trễ ghép câu).

Thời gian = từ lúc bật canary (lưu lượng bắt đầu) tới lúc rollback. Phiên bị ảnh hưởng = số phiên đã vào canary tới lúc rollback (phiên đang chạy giữ phiên bản tới khi đóng). A/A chạy đủ 360 s; kịch bản lỗi tối đa 480 s.

| kịch bản | vòng | rollback | thời gian (s) | phiên canary bị ảnh hưởng / tổng phiên | ngưỡng vi phạm | phiên mới vào canary sau rollback |
|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable | 1 | không |  | 16 / 100 | – | – |
| A/A: canary giống hệt stable | 2 | không |  | 9 / 96 | – | – |
| A/A: canary giống hệt stable | 3 | không |  | 10 / 94 | – | – |
| (a) gói mô hình train 1 epoch | 1 | không |  | 4 / 120 | – | – |
| (a) gói mô hình train 1 epoch | 2 | không |  | 9 / 107 | – | – |
| (a) gói mô hình train 1 epoch | 3 | không |  | 16 / 120 | – | – |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | 1 | **có** | 150.0 | 9 / 48 | first_pass | 0 |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | 2 | **có** | 144.9 | 7 / 48 | first_pass | 0 |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | 3 | **có** | 191.3 | 9 / 64 | first_pass | 0 |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 1 | **có** | 195.1 | 8 / 64 | first_pass, error_rate | 0 |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 2 | **có** | 128.4 | 9 / 48 | first_pass, error_rate | 0 |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 3 | **có** | 131.0 | 5 / 48 | latency_sentence_p95 | 0 |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 1 | **có** | 183.2 | 3 / 56 | latency_frame_p95 | 0 |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 2 | **có** | 217.6 | 3 / 64 | latency_frame_p95 | 0 |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 3 | **có** | 111.5 | 3 / 40 | latency_frame_p95 | 0 |

## Tóm tắt

| kịch bản | mong đợi | rollback | thời gian trung vị (min–max, s) | phiên canary bị ảnh hưởng (trung vị) |
|---|---|---|---|---|
| A/A: canary giống hệt stable | không rollback | 0/3 | – | 10 |
| (a) gói mô hình train 1 epoch | rollback | 0/3 | – | 9 |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | rollback | 3/3 | 150 (145–191) | 9 |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | rollback | 3/3 | 131 (128–195) | 8 |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | rollback | 3/3 | 183 (112–218) | 3 |

**Rollback nhầm (A/A): 0/3 vòng** (mỗi vòng 360 s, ~96 phiên).

## Chỉ số hai bên lúc rollback (hoặc lúc kết thúc nếu không rollback), vòng 1

| kịch bản | bên | phiên | câu gọi LLM | pass lần đầu | tỷ lệ lỗi | p95 frame (ms) | p95 ghép câu (ms) | gloss/phiên | độ tin cậy gloss TB | gloss đúng (replay, recall) |
|---|---|---|---|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable | stable | 84 | 236 | 100% | 0% | 130 | 18 | 7.8 | 0.87 | 98% |
| A/A: canary giống hệt stable | canary | 16 | 43 | 100% | 0% | 122 | 34 | 7.9 | 0.87 | 98% |
| (a) gói mô hình train 1 epoch | stable | 116 | 287 | 100% | 0% | 162 | 25 | 7.8 | 0.87 | 98% |
| (a) gói mô hình train 1 epoch | canary | 4 | 0 | – | – | 197 | 26 | 1.0 | 0.89 | 12% |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | stable | 37 | 89 | 100% | 0% | 117 | 15 | 6.9 | 0.86 | 96% |
| (b) prompt bỏ ví dụ (giả định: 40% lần thử đầu sai) | canary | 9 | 20 | 50% | 0% | 138 | 17 | 7.2 | 0.87 | 100% |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | stable | 48 | 122 | 100% | 0% | 117 | 15 | 7.4 | 0.87 | 98% |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | canary | 8 | 20 | 0% | 100% | 123 | 50 | 7.2 | 0.86 | 97% |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | stable | 53 | 137 | 100% | 0% | 132 | 19 | 7.1 | 0.87 | 98% |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | canary | 3 | 1 | 100% | 0% | 199 | 7 | 2.7 | 0.86 | 92% |

Cột "gloss đúng" chỉ có ở công cụ phát lại (biết nhãn video), máy chủ không có số này.
