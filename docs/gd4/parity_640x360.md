# GĐ4: kiểm tra so khớp MediaPipe web và Python (640x360)

Sinh tự động bởi `python -m tools.mediapipe_parity`. Cách làm và ngưỡng: `docs/gd4_notes.md` §2.

- MediaPipe Python `1.3.0`, npm `@mediapipe/tasks-vision 1.3.0`, cùng file `holistic_landmarker.task` (crc32 `58eaa20e`).
- Trình duyệt: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/158.0.0.0 Safari/537.36
- WebGL: ANGLE (Intel, Intel(R) Iris(R) Xe Graphics (0x0000A7A0) Direct3D11 vs_5_0 ps_5_0, D3D11)
- Frame: hai bản nhận đúng cùng frame và mốc thời gian (crc32 lệch: 0 frame).
- 10 video, 1066 frame. Mô hình gloss đã huấn luyện trên chính các video này (bootstrap), nên phần so gloss chỉ kiểm tra *độ nhạy với khác biệt keypoint*, không phải độ chính xác.

## Bản web `CPU`: KHÔNG ĐẠT

### Keypoint sau chuẩn hóa (đơn vị: bề rộng vai)

| khối | frame so | TB 3D | p95 3D | TB x,y | p95 x,y | max | thứ tự: max/trung vị |
|---|---|---|---|---|---|---|---|
| pose | 1066 | 0.0022 | 0.0235 | 0.0004 | 0.0052 | 0.1062 | 7.95 |
| face | 1066 | 0.0002 | 0.0021 | 0.0002 | 0.0021 | 0.0036 | 2.16 |
| left_hand | 443 | 0.0084 | 0.0923 | 0.0076 | 0.0902 | 0.3300 | 3.30 |
| right_hand | 672 | 0.0050 | 0.1185 | 0.0044 | 0.1147 | 0.3070 | 3.00 |

| tiêu chí | kết quả | ngưỡng | đạt |
|---|---|---|---|
| sai số TB từng điểm (khối xấu nhất) | 0.0084 | ≤ 0.02 | ✅ |
| sai số p95 (khối xấu nhất) | 0.1185 | ≤ 0.05 | ❌ |
| thứ tự điểm (max/trung vị theo chỉ số) | 7.95 | ≤ 5.0 | ❌ |
| trái/phải khớp (1115 lượt tay) | 100.00% | 100% | ✅ |
| tay bị khuất lệch | 1.31% | ≤ 5% | ✅ |
| khối thiếu → null → 0 | 100.00%, bản tin lỗi: 0 | 100% | ✅ |
| cùng argmax từng cửa sổ (`lstm-voc3-bootstrap-20261206-1930`, 133 cửa sổ) | 100.00% | ≥ 95% | ✅ |
| chuỗi gloss phát ra giống hệt (`lstm`) | 10/10 | ≥ 90% | ✅ |
| cùng argmax từng cửa sổ (`transformer-voc3-bootstrap-20261206-1930`, 133 cửa sổ) | 100.00% | ≥ 95% | ✅ |
| chuỗi gloss phát ra giống hệt (`transformer`) | 10/10 | ≥ 90% | ✅ |

Tay khuất lệch: 14 lượt tay; chỉ Python thấy 5, chỉ web thấy 9; nằm trong ±3 frame quanh lúc tay xuất hiện/biến mất (bản Python): 11/14.

Số điểm bản web trả trước khi cắt: {'pose': [33], 'face': [478]} (cắt còn pose 25, mặt 468).

### Theo video

| gloss | loại | frame | TB tay trái | TB tay phải | TB mặt | tay khuất lệch | trái/phải | gloss lstm py → web | gloss transformer py → web |
|---|---|---|---|---|---|---|---|---|---|
| tạm biệt | hai tay | 94 | 0.0003 | 0.0004 | 0.0001 | 0.0% | 100% | tạm biệt → tạm biệt | tạm biệt → tạm biệt |
| chúng tôi | hai tay | 128 | 0.0139 | 0.0202 | 0.0001 | 8.6% | 100% | chúng tôi → chúng tôi | chúng tôi → chúng tôi |
| sức khỏe | hai tay | 85 | 0.0014 | 0.0015 | 0.0002 | 0.0% | 100% | sức khỏe → sức khỏe | sức khỏe → sức khỏe |
| đồ ăn | hai tay, gần mặt | 114 | 0.0036 | 0.0019 | 0.0002 | 0.9% | 100% | đồ ăn → đồ ăn | đồ ăn → đồ ăn |
| ông bà | tay chạm mặt | 112 | 0.0046 | 0.0048 | 0.0002 | 0.0% | 100% | ông bà → ông bà | em trai → em trai |
| hiểu | tay chạm mặt | 117 | – | 0.0005 | 0.0001 | 0.0% | 100% | hiểu → hiểu | hiểu → hiểu |
| chị | hai tay, chạm mặt | 100 | 0.0181 | 0.0022 | 0.0001 | 1.0% | 100% | chị → chị | chị → chị |
| bốn | tay ra khỏi khung, gần mặt | 112 | – | 0.0011 | 0.0002 | 0.0% | 100% | bốn → bốn | bốn → bốn |
| đi | tay ra khỏi khung | 107 | – | 0.0006 | 0.0001 | 0.0% | 100% | đi → đi | đi → đi |
| bố | 23.98 fps, ra khỏi khung | 97 | – | 0.0068 | 0.0007 | 1.0% | 100% | bố → bố | bố → bố |

## Bản web `GPU`: KHÔNG ĐẠT

### Keypoint sau chuẩn hóa (đơn vị: bề rộng vai)

| khối | frame so | TB 3D | p95 3D | TB x,y | p95 x,y | max | thứ tự: max/trung vị |
|---|---|---|---|---|---|---|---|
| pose | 1066 | 0.0459 | 0.1816 | 0.0082 | 0.0343 | 0.5161 | 2.48 |
| face | 1066 | 0.0160 | 0.0225 | 0.0160 | 0.0225 | 0.0262 | 1.21 |
| left_hand | 431 | 0.0344 | 0.1604 | 0.0324 | 0.1597 | 0.3143 | 3.28 |
| right_hand | 664 | 0.0255 | 0.1301 | 0.0240 | 0.1269 | 0.3400 | 2.01 |

| tiêu chí | kết quả | ngưỡng | đạt |
|---|---|---|---|
| sai số TB từng điểm (khối xấu nhất) | 0.0459 | ≤ 0.02 | ❌ |
| sai số p95 (khối xấu nhất) | 0.1816 | ≤ 0.05 | ❌ |
| thứ tự điểm (max/trung vị theo chỉ số) | 3.28 | ≤ 5.0 | ✅ |
| trái/phải khớp (1095 lượt tay) | 100.00% | 100% | ✅ |
| tay bị khuất lệch | 5.82% | ≤ 5% | ❌ |
| khối thiếu → null → 0 | 100.00%, bản tin lỗi: 0 | 100% | ✅ |
| cùng argmax từng cửa sổ (`lstm-voc3-bootstrap-20261206-1930`, 133 cửa sổ) | 99.25% | ≥ 95% | ✅ |
| chuỗi gloss phát ra giống hệt (`lstm`) | 10/10 | ≥ 90% | ✅ |
| cùng argmax từng cửa sổ (`transformer-voc3-bootstrap-20261206-1930`, 133 cửa sổ) | 99.25% | ≥ 95% | ✅ |
| chuỗi gloss phát ra giống hệt (`transformer`) | 10/10 | ≥ 90% | ✅ |

Tay khuất lệch: 62 lượt tay; chỉ Python thấy 25, chỉ web thấy 37; nằm trong ±3 frame quanh lúc tay xuất hiện/biến mất (bản Python): 48/62.

Số điểm bản web trả trước khi cắt: {'pose': [33], 'face': [478]} (cắt còn pose 25, mặt 468).

### Theo video

| gloss | loại | frame | TB tay trái | TB tay phải | TB mặt | tay khuất lệch | trái/phải | gloss lstm py → web | gloss transformer py → web |
|---|---|---|---|---|---|---|---|---|---|
| tạm biệt | hai tay | 94 | 0.0184 | 0.0194 | 0.0163 | 1.1% | 100% | tạm biệt → tạm biệt | tạm biệt → tạm biệt |
| chúng tôi | hai tay | 128 | 0.0482 | 0.0402 | 0.0164 | 21.9% | 100% | chúng tôi → chúng tôi | chúng tôi → chúng tôi |
| sức khỏe | hai tay | 85 | 0.0290 | 0.0214 | 0.0148 | 5.9% | 100% | sức khỏe → sức khỏe | sức khỏe → sức khỏe |
| đồ ăn | hai tay, gần mặt | 114 | 0.0231 | 0.0222 | 0.0150 | 3.5% | 100% | đồ ăn → đồ ăn | đồ ăn → đồ ăn |
| ông bà | tay chạm mặt | 112 | 0.0337 | 0.0264 | 0.0173 | 8.9% | 100% | ông bà → ông bà | em trai → em trai |
| hiểu | tay chạm mặt | 117 | – | 0.0174 | 0.0163 | 0.9% | 100% | hiểu → hiểu | hiểu → hiểu |
| chị | hai tay, chạm mặt | 100 | 0.0441 | 0.0302 | 0.0149 | 10.0% | 100% | chị → chị | chị → chị |
| bốn | tay ra khỏi khung, gần mặt | 112 | – | 0.0177 | 0.0164 | 0.0% | 100% | bốn → bốn | bốn → bốn |
| đi | tay ra khỏi khung | 107 | – | 0.0191 | 0.0156 | 0.9% | 100% | đi → đi | đi → đi |
| bố | 23.98 fps, ra khỏi khung | 97 | – | 0.0288 | 0.0165 | 2.1% | 100% | bố → bố | bố → bố |

## Thời gian MediaPipe mỗi frame (máy dev, frame 640x360)

| cách | p50 ms | p95 ms | FPS keypoint (1000 / TB) |
|---|---|---|---|
| python (CPU) | 97.4 | 116.0 | 10.1 |
| web CPU (Chrome headless) | 235.8 | 268.3 | 4.5 |
| web GPU (Chrome headless) | 116.5 | 145.7 | 7.7 |

Đo trong bài so khớp: trình duyệt headless, frame lấy từ server cục bộ (không phải camera). FPS camera thật đo ở giao diện GĐ4 và đưa lên dashboard GĐ5.
