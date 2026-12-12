# Mẫu bảng và biểu đồ kết quả GĐ7

Sinh bởi `python -m experiments.report --template`. **Chưa có kết quả nào.** Ô trống sẽ được điền bởi `python -m experiments.report --a … --b … --c …`. Ba hình dưới đây vẽ từ **số giả lập ngẫu nhiên**, chỉ để xem bố cục.

## A. Retry và mức xác thực

![MẪU, số liệu giả lập](mau_a.png)

### A1. Tỷ lệ câu theo cách retry và mức xác thực

Ngoặc là khoảng tin cậy 95% (Wilson). "Hợp lệ (chấm chặt)" = câu do LLM viết và đạt format+semantic, chấm cùng một thước cho mọi ô.

| mức xác thực | retry | n | hợp lệ (chấm chặt) | câu sai lọt qua | đạt lần đầu | fallback |
|---|---|---|---|---|---|---|
| format | không retry |  |  |  |  |  |
| format | retry 1 |  |  |  |  |  |
| format | retry 3 |  |  |  |  |  |
| format | retry 3 + báo lỗi |  |  |  |  |  |
| format+semantic | không retry |  |  |  |  |  |
| format+semantic | retry 1 |  |  |  |  |  |
| format+semantic | retry 3 |  |  |  |  |  |
| format+semantic | retry 3 + báo lỗi |  |  |  |  |  |

### A2. Cái giá: số lần gọi, token, chi phí, độ trễ

| mức xác thực | retry | lần gọi TB/câu | token vào / ra | chi phí $ | p50 ms | p95 ms | lỗi format / semantic / gọi |
|---|---|---|---|---|---|---|---|
| format | không retry |  |  |  |  |  |  |
| format | retry 1 |  |  |  |  |  |  |
| format | retry 3 |  |  |  |  |  |  |
| format | retry 3 + báo lỗi |  |  |  |  |  |  |
| format+semantic | không retry |  |  |  |  |  |  |
| format+semantic | retry 1 |  |  |  |  |  |  |
| format+semantic | retry 3 |  |  |  |  |  |  |
| format+semantic | retry 3 + báo lỗi |  |  |  |  |  |  |

### A3. So từng cặp trên cùng câu (McNemar chính xác, chỉ số hợp lệ chấm chặt)

| mức xác thực | so sánh | n | chỉ cách đầu đúng | chỉ cách sau đúng | p |
|---|---|---|---|---|---|
| format | không retry → retry 1 |  |  |  |  |
| format | retry 1 → retry 3 |  |  |  |  |
| format | retry 3 → retry 3 + báo lỗi |  |  |  |  |
| format+semantic | không retry → retry 1 |  |  |  |  |
| format+semantic | retry 1 → retry 3 |  |  |  |  |
| format+semantic | retry 3 → retry 3 + báo lỗi |  |  |  |  |

## B. Xác thực đầu ra công cụ

![MẪU, số liệu giả lập](mau_b.png)

### B1. Lỗi ở đầu ra nhận dạng (gloss), bật/tắt xác thực công cụ

"Đầu ra bẩn" = ghép câu bị lỗi (mất câu), hoặc câu cuối có gloss sai, hoặc độ tin cậy ngoài [0, 1]. "Đủ và đúng gloss" = chuỗi gloss của câu cuối giống hệt chuỗi ký.

| tỷ lệ lỗi bơm | xác thực | n | câu có lỗi bơm | đầu ra bẩn | ghép câu ném lỗi | đủ và đúng gloss | gloss đúng còn giữ | fallback | lần gọi TB | token | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 0% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 10% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 10% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |

### B2. Hậu quả theo loại lỗi (câu chỉ có một loại lỗi, tỷ lệ bơm cao nhất)

| loại lỗi | xác thực | n | đầu ra bẩn | ném lỗi | đủ và đúng gloss | fallback |
|---|---|---|---|---|---|---|
| `unknown_gloss` | bật xác thực |  |  |  |  |  |
| `unknown_gloss` | tắt xác thực |  |  |  |  |  |
| `nan_conf` | bật xác thực |  |  |  |  |  |
| `nan_conf` | tắt xác thực |  |  |  |  |  |
| `conf_over_1` | bật xác thực |  |  |  |  |  |
| `conf_over_1` | tắt xác thực |  |  |  |  |  |
| `none_gloss` | bật xác thực |  |  |  |  |  |
| `none_gloss` | tắt xác thực |  |  |  |  |  |
| `window_order` | bật xác thực |  |  |  |  |  |
| `window_order` | tắt xác thực |  |  |  |  |  |

### B3. Lỗi ở keypoint, bật/tắt xác thực công cụ (không có LLM)

Gói `…`,  lượt ký từ  video QIPEDC mà gói đã học: chỉ so bật với tắt.

| tỷ lệ frame lỗi | xác thực | frame lỗi | frame lỗi bị chặn | gloss nhận đúng | phát nhầm / 100 từ | F1 | frame ném lỗi |
|---|---|---|---|---|---|---|---|
| 0% | bật xác thực |  |  |  |  |  |  |
| 0% | tắt xác thực |  |  |  |  |  |  |
| 10% | bật xác thực |  |  |  |  |  |  |
| 10% | tắt xác thực |  |  |  |  |  |  |
| 30% | bật xác thực |  |  |  |  |  |  |
| 30% | tắt xác thực |  |  |  |  |  |  |
| 50% | bật xác thực |  |  |  |  |  |  |
| 50% | tắt xác thực |  |  |  |  |  |  |

## C. Cổng phát hành, canary và rollback

![MẪU, số liệu giả lập](mau_c.png)

Seed mới 7000+vòng (GĐ6 hiệu chỉnh trên seed 0–999). Canary 50% số phiên.

### C1. Cổng phát hành

Ô = canary / stable. Máy chủ đặt router 100% vào canary để thấy cổng có chặn thật.

| canary | accuracy | macro-F1 | phát nhầm / 100 từ | pass schema lần đầu | cổng | phiên canary / tổng |
|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable |  |  |  |  |  |  |
| (a) gói mô hình train 1 epoch |  |  |  |  |  |  |
| (b) prompt bỏ ví dụ |  |  |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) |  |  |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận |  |  |  |  |  |  |

### C2. Rollback khi bỏ qua cổng

| kịch bản | mong đợi | rollback | thời gian, trung vị (min–max, s) | phiên bị ảnh hưởng (từng vòng) | ngưỡng vi phạm | phiên mới vào canary sau rollback |
|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable | không |  |  |  |  |  |
| (a) gói mô hình train 1 epoch | rollback |  |  |  |  |  |
| (b) prompt bỏ ví dụ | rollback |  |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | rollback |  |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | rollback |  |  |  |  |  |

### C3. Pass schema lần đầu đo được (thay cho giả định 40% lần đầu sai của GĐ6 ở kịch bản b)

| kịch bản | vòng | stable | canary | câu stable | câu canary |
|---|---|---|---|---|---|
| A/A: canary giống hệt stable | 1 |  |  |  |  |
| A/A: canary giống hệt stable | 2 |  |  |  |  |
| A/A: canary giống hệt stable | 3 |  |  |  |  |
| (a) gói mô hình train 1 epoch | 1 |  |  |  |  |
| (a) gói mô hình train 1 epoch | 2 |  |  |  |  |
| (a) gói mô hình train 1 epoch | 3 |  |  |  |  |
| (b) prompt bỏ ví dụ | 1 |  |  |  |  |
| (b) prompt bỏ ví dụ | 2 |  |  |  |  |
| (b) prompt bỏ ví dụ | 3 |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 1 |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 2 |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | 3 |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 1 |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 2 |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | 3 |  |  |  |  |
