# Ghi chú cho GĐ3: ghép câu bằng LLM

Người dùng yêu cầu ngày 06/12/2026, áp dụng khi làm GĐ3.

## 1. Ví dụ trong system prompt chỉ dùng từ của từ điển 30 từ

Ví dụ gốc trong đặc tả có các từ `tôi`, `học`, `ngày mai`. Cả ba **không còn trong từ điển** (vocab v3),
nên ví dụ phải đổi sang từ có thật trong `backend/resources/vocab.json`. Nếu không, LLM được "dạy"
bằng gloss mà mô hình nhận dạng không bao giờ sinh ra.

## 2. Quy tắc mới: không suy diễn gloss sang nghĩa khác

Mỗi gloss giữ đúng nghĩa của nó. Một số từ được chọn để **thay thế** từ gốc không có trên QIPEDC
(xem `docs/data_sources.md` §2.1), và LLM không được dịch ngược về từ gốc:

| gloss | KHÔNG được dịch thành |
|---|---|
| vui mừng | cảm ơn |
| chúng tôi | tôi |
| ông bà | anh |
| em trai | em (nói chung) |
| đồ ăn | ăn |
| đi học | học |
| tháng | ngày mai |
| sức khỏe | khỏe (tính từ) |

Được dùng các biến thể ngữ pháp tự nhiên của **chính gloss đó**, ví dụ "vui mừng" thành "rất vui",
"sức khỏe" thành "khỏe không". Không được đổi sang một khái niệm khác.

## 3. Bản nháp system prompt

```
Chuyển chuỗi gloss Ngôn ngữ Ký hiệu Việt Nam (kèm độ tin cậy) thành
một câu tiếng Việt tự nhiên.
- Được thêm hư từ (sẽ, đã, đang, thì, là, có, không...) và sắp xếp lại trật tự từ
  để câu đúng ngữ pháp, nhưng không thêm ý mới.
- Giữ đúng nghĩa từng gloss, không suy diễn sang nghĩa khác
  (ví dụ "vui mừng" không được dịch thành "cảm ơn").
- Gloss có độ tin cậy < 0.6 đưa vào uncertain_glosses.
- Nếu không thành câu có nghĩa: nối gloss bằng dấu phẩy, confidence thấp.
- Chỉ trả về JSON:
  {"glosses":[...],"sentence_vi":"...","confidence":0.0,"uncertain_glosses":[...]}
Ví dụ:
Input: chúng tôi:0.95|đi học:0.90|ba:0.88|tháng:0.55
Output: {"glosses":["chúng tôi","đi học","ba","tháng"],"sentence_vi":"Chúng tôi đi học ba tháng.","confidence":0.8,"uncertain_glosses":["tháng"]}
```

Ví dụ này có 4 gloss đều nằm trong từ điển (đại từ, hành động, số đếm, thời gian). Nó cũng minh hoạ
gloss có độ tin cậy dưới 0.6 được đưa vào `uncertain_glosses`.

## 4. Kiểm tra tự động cần có ở GĐ3
- Test: mọi gloss trong ví dụ của prompt đều thuộc `load_vocab()`. Khi đổi từ điển mà quên sửa prompt,
  test sẽ báo lỗi.
- `SignTranslation.glosses` phải khớp chuỗi gloss đầu vào và thuộc từ điển.
- Tập kiểm thử gồm các cặp như ở mục 2 ("vui mừng" không được thành "cảm ơn"…) để đo tỷ lệ suy diễn sai.
