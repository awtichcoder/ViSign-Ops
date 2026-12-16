# A/A cho cổng phát hành và cỡ mẫu cần có

Sinh bởi `python -m tools.gate_aa` (2026-12-12). **LLM mock, chưa có số liệu LLM thật.** Seed mới: 8001+ (GĐ6 dùng 0–999, thí nghiệm C dùng 7001–7003).

Quy tắc: chặn khi cận tin cậy 95% một phía của (canary − stable) vượt biên. Biên: pass schema 3 điểm, accuracy và macro-F1 X = 2 điểm, phát nhầm 1 trên 100 từ. Cỡ mẫu hiện tại: 300 chuỗi gloss mỗi bên, 300 lượt ký.

## 1. Cổng đầy đủ, canary giống hệt stable

Đạt 3/5 seed, mock sai lần đầu 5% ở cả hai bên. Phần nhận dạng cho hiệu đúng bằng 0 ở mọi seed vì cùng một mô hình chấm trên cùng dữ liệu: đây là hệ quả của cách dựng, không phải bằng chứng về tỷ lệ chặn nhầm.

## 2. Chặn nhầm ở điều kiện pass schema

Đi đúng đường ghép câu thật, 300 chuỗi mỗi bên, 200 lần lặp. Hai bên có cùng tỷ lệ sai lần đầu, lỗi độc lập với nhau.

| tỷ lệ sai lần đầu của cả hai bên | chặn nhầm |
|---|---|
| 0% | 0/200 (0%) |
| 2% | 40/200 (20%) |
| 5% | 90/200 (45%) |
| 10% | 135/200 (68%) |
| 20% | 153/200 (76%) |

## 3. Chặn nhầm theo cỡ mẫu

Mô phỏng 20000 lần mỗi ô, cùng hàm tính cận với cổng. n = số chuỗi gloss mỗi bên.

**Biên 3 điểm, lỗi hai bên độc lập (xấu nhất)**

| sai lần đầu | n = 200 | n = 300 | n = 600 | n = 1200 |
|---|---|---|---|---|
| 2% | 40% | 22% | 3% | 0% |
| 5% | 63% | 50% | 24% | 4% |
| 10% | 75% | 67% | 47% | 21% |
| 20% | 81% | 77% | 65% | 42% |

**Biên 3 điểm, một nửa số lỗi do câu khó, hai bên cùng sai**

| sai lần đầu | n = 200 | n = 300 | n = 600 | n = 1200 |
|---|---|---|---|---|
| 2% | 20% | 7% | 0% | 0% |
| 5% | 45% | 29% | 6% | 0% |
| 10% | 62% | 50% | 24% | 4% |
| 20% | 75% | 67% | 47% | 20% |

**Biên 5 điểm, lỗi hai bên độc lập (xấu nhất)**

| sai lần đầu | n = 200 | n = 300 | n = 600 | n = 1200 |
|---|---|---|---|---|
| 2% | 7% | 1% | 0% | 0% |
| 5% | 29% | 14% | 1% | 0% |
| 10% | 51% | 35% | 12% | 1% |
| 20% | 65% | 54% | 30% | 8% |

**Biên 5 điểm, một nửa số lỗi do câu khó, hai bên cùng sai**

| sai lần đầu | n = 200 | n = 300 | n = 600 | n = 1200 |
|---|---|---|---|---|
| 2% | 1% | 0% | 0% | 0% |
| 5% | 11% | 2% | 0% | 0% |
| 10% | 29% | 14% | 1% | 0% |
| 20% | 50% | 35% | 11% | 1% |

Số chuỗi mỗi bên cần có để chặn nhầm không quá mức mong muốn (bước 50, tìm tới 4000):

| sai lần đầu | lỗi | biên 3, chặn nhầm ≤ 20% | biên 3, ≤ 10% | biên 5, ≤ 20% | biên 5, ≤ 10% |
|---|---|---|---|---|---|
| 2% | độc lập | 350 | 450 | 150 | 200 |
| 2% | nửa chung | 200 | 300 | 150 | 150 |
| 5% | độc lập | 700 | 950 | 300 | 350 |
| 5% | nửa chung | 400 | 550 | 200 | 250 |
| 10% | độc lập | 1300 | 1800 | 500 | 650 |
| 10% | nửa chung | 700 | 900 | 250 | 350 |
| 20% | độc lập | 2200 | 3050 | 850 | 1100 |
| 20% | nửa chung | 1250 | 1700 | 450 | 650 |

## 4. Bắt đúng khi canary kém thật (biên 3 điểm, lỗi độc lập)

Hàng "kém 3 điểm" là đúng ở biên: 100% trừ đi ô đó là khả năng lọt, theo thiết kế không quá khoảng 5%.

| stable sai | canary kém thật | n = 200 | n = 300 | n = 600 | n = 1200 |
|---|---|---|---|---|---|
| 2% | 3 điểm | 95% | 95% | 95% | 95% |
| 2% | 5 điểm | 100% | 100% | 100% | 100% |
| 2% | 10 điểm | 100% | 100% | 100% | 100% |
| 2% | 37 điểm | 100% | 100% | 100% | 100% |
| 10% | 3 điểm | 95% | 95% | 95% | 95% |
| 10% | 5 điểm | 99% | 99% | 100% | 100% |
| 10% | 10 điểm | 100% | 100% | 100% | 100% |
| 10% | 37 điểm | 100% | 100% | 100% | 100% |

## 5. Hai mô hình nhận dạng khác nhau nhưng tốt như nhau

Accuracy, biên X = 2 điểm, một nửa số lỗi chung, các mẫu coi là độc lập (thực tế cụm theo người ký nên còn khó hơn). n = số mẫu test.

| tỷ lệ sai của cả hai | n = 150 | n = 450 | n = 1500 | n = 5000 |
|---|---|---|---|---|
| 5% | 75% | 44% | 4% | 0% |
| 10% | 81% | 61% | 20% | 0% |
| 20% | 87% | 74% | 42% | 5% |

Phát nhầm, biên 1 trên 100 từ, n = số lượt ký:

| phát nhầm của cả hai, trên 100 từ | n = 60 | n = 300 | n = 1500 | n = 5000 |
|---|---|---|---|---|
| 0% | 100% | 0% | 0% | 0% |
| 1% | 99% | 72% | 16% | 0% |
| 3% | 94% | 83% | 53% | 10% |
