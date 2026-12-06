# Độ giống nhau giữa các động tác tham chiếu

| gloss | mã QIPEDC | vùng | gần nhất | DTW | 2 từ gần nhất tiếp theo |
|---|---|---|---|---|---|
| chào | W00489 | khong_ghi | không | 1.05 | chín 1.11, đi học 1.16 |
| vui mừng | W03889N | nam | sức khỏe | 2.51 | không 2.88, mười 2.91 |
| xin lỗi | W03990 | khong_ghi | chúng tôi | 2.26 | ông bà 2.31, đồ ăn 2.47 |
| tạm biệt | W03075 | khong_ghi | chị | 1.84 | bốn 2.90, hai 2.93 |
| chúng tôi | D0134 | khong_ghi | chị | 2.19 | xin lỗi 2.26, ông bà 2.49 |
| bạn | W00110N | nam | giúp đỡ | 2.68 | làm việc 2.73, chúng tôi 3.17 |
| bố | W00325 | khong_ghi | hiểu | 0.78 ⚠ | chín 1.16, không 1.17 |
| mẹ | W02110 | khong_ghi | ba | 1.20 | hai 1.31, một 1.39 |
| ông bà | D0151N | nam | em trai | 1.16 | đi học 1.39, chín 1.60 |
| chị | W00570N | nam | tạm biệt | 1.84 | chúng tôi 2.19, ông bà 2.33 |
| em trai | W01352N | nam | hiểu | 1.08 | ông bà 1.16, bố 1.21 |
| đồ ăn | D0444 | khong_ghi | làm việc | 2.11 | sức khỏe 2.14, ông bà 2.27 |
| làm việc | W01928 | khong_ghi | đồ ăn | 2.11 | ông bà 2.13, đi học 2.25 |
| đi | W01190 | khong_ghi | bảy | 1.18 | một 1.19, mười 1.39 |
| đi học | W01191 | khong_ghi | chào | 1.16 | chín 1.18, không 1.24 |
| giúp đỡ | W01497N | nam | sức khỏe | 2.27 | làm việc 2.39, bạn 2.68 |
| hiểu | W01591N | nam | bố | 0.78 ⚠ | em trai 1.08, chào 1.17 |
| sức khỏe | W03043 | khong_ghi | đồ ăn | 2.14 | làm việc 2.25, giúp đỡ 2.27 |
| tháng | W03167N | nam | vui mừng | 3.06 | em trai 3.24, ông bà 3.24 |
| không | D0529 | khong_ghi | chín | 0.76 ⚠ | mười 0.82, bốn 0.97 |
| một | D0530 | khong_ghi | bảy | 0.66 ⚠ | hai 0.74, mười 0.79 |
| hai | D0531 | khong_ghi | tám | 0.66 ⚠ | ba 0.73, một 0.74 |
| ba | D0532 | khong_ghi | hai | 0.73 ⚠ | bốn 0.75, năm 0.85 |
| bốn | D0533 | khong_ghi | năm | 0.68 ⚠ | ba 0.75, hai 0.93 |
| năm | D0534 | khong_ghi | bốn | 0.68 ⚠ | ba 0.85, tám 0.97 |
| sáu | D0535N | nam | mười | 0.89 ⚠ | bảy 0.91, một 1.05 |
| bảy | D0536 | khong_ghi | một | 0.66 ⚠ | mười 0.70, sáu 0.91 |
| tám | D0537 | khong_ghi | hai | 0.66 ⚠ | bảy 0.92, ba 0.95 |
| chín | D0538 | khong_ghi | không | 0.76 ⚠ | mười 1.01, chào 1.11 |
| mười | D0539 | khong_ghi | bảy | 0.70 ⚠ | một 0.79, không 0.82 |

30 từ, DTW giữa các cặp: trung vị 2.63, nhỏ nhất 0.66. ⚠ = dưới ngưỡng chấp nhận 1.0

12 cặp giống nhau nhất (dễ nhầm):
- một ↔ bảy: 0.66
- hai ↔ tám: 0.66
- bốn ↔ năm: 0.68
- bảy ↔ mười: 0.70
- hai ↔ ba: 0.73
- một ↔ hai: 0.74
- ba ↔ bốn: 0.75
- không ↔ chín: 0.76
- bố ↔ hiểu: 0.78
- một ↔ mười: 0.79
- không ↔ mười: 0.82
- ba ↔ năm: 0.85
