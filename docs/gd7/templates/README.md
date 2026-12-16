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

| mức xác thực | so sánh | n | chỉ cách đầu đúng | chỉ cách sau đúng | p | p (Holm, 6 phép so) |
|---|---|---|---|---|---|---|
| format | không retry → retry 1 |  |  |  |  |  |
| format | retry 1 → retry 3 |  |  |  |  |  |
| format | retry 3 → retry 3 + báo lỗi |  |  |  |  |  |
| format+semantic | không retry → retry 1 |  |  |  |  |  |
| format+semantic | retry 1 → retry 3 |  |  |  |  |  |
| format+semantic | retry 3 → retry 3 + báo lỗi |  |  |  |  |  |

## B. Xác thực đầu ra công cụ

![MẪU, số liệu giả lập](mau_b.png)

"Câu sai" = câu cuối khác chuỗi đã ký ở bất kỳ điểm nào, kể cả thiếu gloss hoặc không có câu. "Lỗi lọt tới người dùng" = mất câu vì ném lỗi, có gloss không hề được ký, hoặc độ tin cậy ngoài [0, 1].

## B-G. Lỗi ở đầu ra nhận dạng (gloss)

### G1. Theo tỷ lệ bơm lỗi

Hàng 0% là điều kiện thường. Ngoặc là khoảng tin cậy 95% (Wilson).

| tỷ lệ gloss lỗi | xác thực | số câu | câu có lỗi bơm | câu sai | lỗi lọt tới người dùng | lỗi ở bước ghép câu | fallback | ghép câu ném lỗi | gloss đúng còn giữ | lần gọi TB | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 0% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |

### G2. Bật so với tắt trên cùng câu (McNemar chính xác)

| tỷ lệ gloss lỗi | chỉ số | số câu | chỉ bật bị | chỉ tắt bị | p |
|---|---|---|---|---|---|
| 5% | câu sai |  |  |  |  |
| 5% | lỗi lọt tới người dùng |  |  |  |  |
| 5% | lỗi ở bước ghép câu |  |  |  |  |
| 5% | fallback |  |  |  |  |
| 5% | ghép câu ném lỗi (mất câu) |  |  |  |  |
| 20% | câu sai |  |  |  |  |
| 20% | lỗi lọt tới người dùng |  |  |  |  |
| 20% | lỗi ở bước ghép câu |  |  |  |  |
| 20% | fallback |  |  |  |  |
| 20% | ghép câu ném lỗi (mất câu) |  |  |  |  |

### G3. Theo loại lỗi (câu chỉ có một loại lỗi, tỷ lệ bơm cao nhất)

| loại lỗi | xác thực | số câu | câu sai | lỗi lọt tới người dùng | lỗi ở bước ghép câu | fallback | ghép câu ném lỗi (mất câu) |
|---|---|---|---|---|---|---|---|
| `unknown_gloss` | bật xác thực |  |  |  |  |  |  |
| `unknown_gloss` | tắt xác thực |  |  |  |  |  |  |
| `conf_out_of_range` | bật xác thực |  |  |  |  |  |  |
| `conf_out_of_range` | tắt xác thực |  |  |  |  |  |  |
| `window_inverted` | bật xác thực |  |  |  |  |  |  |
| `window_inverted` | tắt xác thực |  |  |  |  |  |  |

## B-K. Lỗi ở keypoint

Gói `…`,  lượt ký ( câu) từ  video QIPEDC mà gói đã học: chỉ so bật với tắt.

### K1. Theo tỷ lệ bơm lỗi

Hàng 0% là điều kiện thường. Ngoặc là khoảng tin cậy 95% (Wilson).

| tỷ lệ frame lỗi | xác thực | số câu | câu có lỗi bơm | câu sai | lỗi lọt tới người dùng | lỗi ở bước ghép câu | fallback | ghép câu ném lỗi | gloss đúng còn giữ | lần gọi TB | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 0% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 5% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | bật xác thực |  |  |  |  |  |  |  |  |  |  |
| 20% | tắt xác thực |  |  |  |  |  |  |  |  |  |  |

### K2. Bật so với tắt trên cùng câu (McNemar chính xác)

| tỷ lệ frame lỗi | chỉ số | số câu | chỉ bật bị | chỉ tắt bị | p |
|---|---|---|---|---|---|
| 5% | câu sai |  |  |  |  |
| 5% | lỗi lọt tới người dùng |  |  |  |  |
| 5% | lỗi ở bước ghép câu |  |  |  |  |
| 5% | fallback |  |  |  |  |
| 5% | ghép câu ném lỗi (mất câu) |  |  |  |  |
| 20% | câu sai |  |  |  |  |
| 20% | lỗi lọt tới người dùng |  |  |  |  |
| 20% | lỗi ở bước ghép câu |  |  |  |  |
| 20% | fallback |  |  |  |  |
| 20% | ghép câu ném lỗi (mất câu) |  |  |  |  |

### K3. Theo loại lỗi (câu chỉ có một loại lỗi, tỷ lệ bơm cao nhất)

| loại lỗi | xác thực | số câu | câu sai | lỗi lọt tới người dùng | lỗi ở bước ghép câu | fallback | ghép câu ném lỗi (mất câu) |
|---|---|---|---|---|---|---|---|
| `wrong_dim` | bật xác thực |  |  |  |  |  |  |
| `wrong_dim` | tắt xác thực |  |  |  |  |  |  |
| `nan` | bật xác thực |  |  |  |  |  |  |
| `nan` | tắt xác thực |  |  |  |  |  |  |
| `out_of_frame` | bật xác thực |  |  |  |  |  |  |
| `out_of_frame` | tắt xác thực |  |  |  |  |  |  |
| `ts_backward` | bật xác thực |  |  |  |  |  |  |
| `ts_backward` | tắt xác thực |  |  |  |  |  |  |

### K4. Nhận dạng và frame

| tỷ lệ frame lỗi | xác thực | frame lỗi | bị cổng loại | frame ném lỗi | gloss nhận đúng | phát nhầm / 100 từ |
|---|---|---|---|---|---|---|
| 0% | bật xác thực |  |  |  |  |  |
| 0% | tắt xác thực |  |  |  |  |  |
| 5% | bật xác thực |  |  |  |  |  |
| 5% | tắt xác thực |  |  |  |  |  |
| 20% | bật xác thực |  |  |  |  |  |
| 20% | tắt xác thực |  |  |  |  |  |

## C. Cổng phát hành, canary và rollback

![MẪU, số liệu giả lập](mau_c.png)

Seed mới 7000+vòng (GĐ6 hiệu chỉnh trên seed 0–999). Canary 50% số phiên.

### C1. Cổng phát hành

Ô = canary / stable, ngoặc là cận 95% một phía của hiệu (đơn vị %). Máy chủ đặt router 100% vào canary để thấy cổng có chặn thật.

| canary | accuracy | macro-F1 | phát nhầm / 100 từ | pass schema lần đầu | cổng | phiên canary / tổng |
|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable |  |  |  |  |  |  |
| (a) gói mô hình train 1 epoch |  |  |  |  |  |  |
| (b) prompt bỏ ví dụ |  |  |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) |  |  |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận |  |  |  |  |  |  |

### C2. Rollback khi bỏ qua cổng

Chỉ số chính: số câu và thời gian từ lúc bật canary tới lúc phát hiện. Trung vị (nhỏ nhất–lớn nhất) của các vòng có rollback.

| kịch bản | mong đợi | rollback | câu gọi LLM của canary | câu gọi LLM cả hai bên | thời gian (s) | phiên bị ảnh hưởng ở 50% (từng vòng) | ngưỡng vi phạm | phiên mới vào canary sau rollback |
|---|---|---|---|---|---|---|---|---|
| A/A: canary giống hệt stable | không |  |  |  |  |  |  |  |
| (a) gói mô hình train 1 epoch | rollback |  |  |  |  |  |  |  |
| (b) prompt bỏ ví dụ | rollback |  |  |  |  |  |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) | rollback |  |  |  |  |  |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận | rollback |  |  |  |  |  |  |  |

**Quy đổi sang canary 10% (ƯỚC TÍNH, không phải số đo).** Mô phỏng: rollback cần cùng số câu (hoặc frame) ở phía canary, câu đến đều theo số phiên, mỗi phiên vào canary với xác suất 10%. Ngoặc là khoảng 5–95% của mô phỏng. Cách tính: `experiments.exp_c_canary.at_percent`.

| kịch bản | phiên bị ảnh hưởng, ước tính ở 10% (từng vòng) | thời gian, ước tính ở 10%, s (từng vòng) |
|---|---|---|
| A/A: canary giống hệt stable |  |  |
| (a) gói mô hình train 1 epoch |  |  |
| (b) prompt bỏ ví dụ |  |  |
| (c) schema sai (bắt thêm trường prompt không yêu cầu) |  |  |
| (d) mô hình canary chậm thêm 80 ms/lần suy luận |  |  |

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
