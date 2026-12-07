# GĐ4: chuỗi gloss khi pipeline live chạy ở FPS thấp

Sinh tự động bởi `python -m tools.fps_robustness`. Cấu hình frame live: `1280x720_q90`. 10 video QIPEDC; MediaPipe chạy lại trên đúng các frame được giữ. Mô hình bootstrap đã học chính các video này: đây là kiểm tra độ bền khi đổi FPS, không phải độ chính xác trên người ký mới.

| gói | 8 FPS: giống FPS gốc | 10 FPS: giống FPS gốc | 15 FPS: giống FPS gốc | 8 FPS: đúng nhãn | 10 FPS: đúng nhãn | 15 FPS: đúng nhãn | FPS gốc: đúng nhãn |
|---|---|---|---|---|---|---|---|
| `lstm-voc3-bootstrap-20261206-1930` | 9/10 | 10/10 | 10/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| `lstm-voc3-bootstrap-20261207-1249` | 9/10 | 10/10 | 10/10 | 9/10 | 10/10 | 10/10 | 10/10 |
| `lstm-voc3-bootstrap-20261207-1328` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| `transformer-voc3-bootstrap-20261206-1930` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| `transformer-voc3-bootstrap-20261207-1249` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |
| `transformer-voc3-bootstrap-20261207-1328` | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 | 10/10 |

## Theo video

| gloss | loại | `lstm…1930` gốc → 8 / 10 / 15 | `lstm…1249` gốc → 8 / 10 / 15 | `lstm…1328` gốc → 8 / 10 / 15 | `transformer…1930` gốc → 8 / 10 / 15 | `transformer…1249` gốc → 8 / 10 / 15 | `transformer…1328` gốc → 8 / 10 / 15 |
|---|---|---|---|---|---|---|---|
| tạm biệt | hai tay | tạm biệt → tạm biệt → tạm biệt → tạm biệt | tạm biệt → tạm biệt → tạm biệt → tạm biệt | tạm biệt → tạm biệt → tạm biệt → tạm biệt | tạm biệt → tạm biệt → tạm biệt → tạm biệt | tạm biệt → tạm biệt → tạm biệt → tạm biệt | tạm biệt → tạm biệt → tạm biệt → tạm biệt |
| chúng tôi | hai tay | chúng tôi → chúng tôi → chúng tôi → chúng tôi | chúng tôi → chúng tôi → chúng tôi → chúng tôi | chúng tôi → chúng tôi → chúng tôi → chúng tôi | chúng tôi → chúng tôi → chúng tôi → chúng tôi | chúng tôi → chúng tôi → chúng tôi → chúng tôi | chúng tôi → chúng tôi → chúng tôi → chúng tôi |
| sức khỏe | hai tay | sức khỏe → sức khỏe → sức khỏe → sức khỏe | sức khỏe → sức khỏe → sức khỏe → sức khỏe | sức khỏe → sức khỏe → sức khỏe → sức khỏe | sức khỏe → sức khỏe → sức khỏe → sức khỏe | sức khỏe → sức khỏe → sức khỏe → sức khỏe | sức khỏe → sức khỏe → sức khỏe → sức khỏe |
| đồ ăn | hai tay, gần mặt | đồ ăn → đồ ăn → đồ ăn → đồ ăn | đồ ăn → đồ ăn → đồ ăn → đồ ăn | đồ ăn → đồ ăn → đồ ăn → đồ ăn | đồ ăn → đồ ăn → đồ ăn → đồ ăn | đồ ăn → đồ ăn → đồ ăn → đồ ăn | đồ ăn → đồ ăn → đồ ăn → đồ ăn |
| ông bà | tay chạm mặt | ông bà → ∅ → ông bà → ông bà | ông bà → ∅ → ông bà → ông bà | ông bà → ông bà → ông bà → ông bà | ông bà → ông bà → ông bà → ông bà | ông bà → ông bà → ông bà → ông bà | ông bà → ông bà → ông bà → ông bà |
| hiểu | tay chạm mặt | hiểu → hiểu → hiểu → hiểu | hiểu → hiểu → hiểu → hiểu | hiểu → hiểu → hiểu → hiểu | hiểu → hiểu → hiểu → hiểu | hiểu → hiểu → hiểu → hiểu | hiểu → hiểu → hiểu → hiểu |
| chị | hai tay, chạm mặt | chị → chị → chị → chị | chị → chị → chị → chị | chị → chị → chị → chị | chị → chị → chị → chị | chị → chị → chị → chị | chị → chị → chị → chị |
| bốn | tay ra khỏi khung, gần mặt | bốn → bốn → bốn → bốn | bốn → bốn → bốn → bốn | bốn → bốn → bốn → bốn | bốn → bốn → bốn → bốn | bốn → bốn → bốn → bốn | bốn → bốn → bốn → bốn |
| đi | tay ra khỏi khung | đi → đi → đi → đi | đi → đi → đi → đi | đi → đi → đi → đi | đi → đi → đi → đi | đi → đi → đi → đi | đi → đi → đi → đi |
| bố | 23.98 fps, ra khỏi khung | bố → bố → bố → bố | bố → bố → bố → bố | bố → bố → bố → bố | bố → bố → bố → bố | bố → bố → bố → bố | bố → bố → bố → bố |
