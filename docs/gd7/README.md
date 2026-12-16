# GĐ7: thí nghiệm A, B, C

**Trạng thái: đã chuẩn bị, CHƯA chạy với LLM thật, chưa có kết quả nào.** Thư mục này mới có thiết kế, cách chạy và
[mẫu bảng, biểu đồ](templates/README.md). Mọi script đã được thử trọn đường ống bằng LLM mock; số mock không được lưu ở đây.

| thí nghiệm | câu hỏi | script |
|---|---|---|
| A | Retry và mức xác thực đổi tỷ lệ câu hợp lệ, độ trễ, chi phí ra sao? | `experiments/exp_a_retry.py` |
| B | Xác thực đầu ra công cụ (gloss, keypoint) chặn được gì, và mất gì? | `experiments/exp_b_tool_validation.py` |
| C | Cổng phát hành và rollback có bắt được canary kém, có báo nhầm không? | `experiments/exp_c_canary.py` |

## 1. Quy tắc chung

- Script **từ chối chạy khi `MOCK_LLM=true`**, trừ khi có `--allow-mock`. Kết quả mock mang hậu tố `_MOCK`, có dòng cảnh báo,
  không được commit, và `experiments.report` từ chối đưa chúng vào thư mục này.
- `--plan` in số lần gọi và token ước lượng mà không gọi LLM. `--max-calls` là hạn mức cứng. Endpoint lỗi 5 lần liên tiếp thì dừng.
- Mỗi câu (A) và mỗi vòng (C) xong được ghi ngay vào file `_raw.jsonl`. Bị dừng giữa chừng thì chạy tiếp bằng `--resume <file>`.
  B không có `--resume`: bị dừng thì chạy lại.
- Chỉ chuỗi gloss dạng văn bản được gửi lên LLM.
- Cache ghép câu tắt trong cả ba thí nghiệm.

## 2. Bộ câu cố định

[`experiments/sequences/gloss_sequences_v1.json`](../../experiments/sequences/gloss_sequences_v1.json), sinh bởi
`experiments/gloss_sequences.py` (seed 20261212; `--check` kiểm tra file khớp với code):

- 120 chuỗi từ 31 từ: 12 câu 1 gloss, và 27 câu cho mỗi độ dài 2, 3, 4, 5. Mỗi từ xuất hiện 11–23 lần;
- khoảng một nửa theo mẫu câu hợp lý, một nửa là gloss ngẫu nhiên (khó, có thể không thành câu tự nhiên);
- 40 chuỗi có 1–2 gloss độ tin cậy thấp (0,30–0,59, dưới ngưỡng "không chắc" 0,6).

Câu 1 gloss không gọi LLM: A bỏ qua (còn 108 câu), B vẫn dùng vì gloss lỗi vẫn tới được người dùng.

## 3. Thí nghiệm A: retry và VALIDATION_LEVEL

8 ô = 4 cách retry × 2 mức xác thực, trên cùng 108 câu:

| cách retry | số lần thử lại | khi thử lại |
|---|---|---|
| không retry | 0 | – |
| retry 1 | 1 | gửi lại y nguyên yêu cầu |
| retry 3 | 3 | gửi lại y nguyên yêu cầu |
| retry 3 + báo lỗi | 3 | gửi kèm đầu ra sai và thông báo lỗi |

- **Một thước đo chung.** Mức `format` bỏ qua lỗi về nghĩa, nên so tỷ lệ "đạt" của hai mức với nhau là không công bằng. Mọi câu
  cuối được chấm lại bằng `format+semantic`. Chỉ số chính là **hợp lệ (chấm chặt)**; **câu sai lọt qua** là câu ô đó chấp
  nhận nhưng không đạt khi chấm chặt.
- Thứ tự chạy xáo trộn có seed, 8 ô xen kẽ trong từng câu, để lúc endpoint chậm không dồn vào một ô.
- So từng cặp trên cùng câu bằng McNemar chính xác. Có 6 phép so, nên p quanh 0,05 chưa nên coi là chắc chắn.
- Nhiệt độ đang là 0 (`LLM_TEMPERATURE`). Gửi lại y nguyên ở nhiệt độ 0 có thể cho lại gần đúng đầu ra cũ, nên "retry 1" và
  "retry 3" có thể ít tác dụng. Đó là một phần của điều cần đo.

## 4. Thí nghiệm B: bật/tắt xác thực đầu ra công cụ

Bơm lỗi có seed vào đầu ra công cụ: 0, 5, 10, 20% số gloss; 0, 10, 30, 50% số frame. Tỷ lệ cao chứa mọi lỗi của tỷ lệ thấp. Xác thực đầu ra **LLM**
luôn bật như khi chạy thật (retry 3 + báo lỗi): thí nghiệm chỉ thay cổng xác thực **công cụ**.

**Gloss (có gọi LLM).** Năm loại lỗi: từ ngoài từ điển, độ tin cậy NaN, độ tin cậy > 1, gloss rỗng, cửa sổ thời gian ngược.
- *Đầu ra bẩn*: ghép câu ném lỗi (mất câu), câu cuối có gloss sai, hoặc độ tin cậy ngoài [0, 1].
- *Đủ và đúng gloss*: chuỗi gloss của câu cuối giống hệt chuỗi ký.
- Cổng xác thực **bỏ** gloss lỗi chứ không sửa, nên bật xác thực làm câu sạch hơn nhưng **thiếu** gloss. Với hai loại lỗi mà
  gloss vẫn đúng (cửa sổ ngược, độ tin cậy > 1), tắt xác thực giữ được gloss đúng. Cái giá này được tính vào kết quả.
- Đầu vào LLM giống hệt nhau chỉ gọi một lần và dùng chung, nên chênh lệch bật/tắt chỉ đến từ câu có lỗi.

**Keypoint (không có LLM).** Luồng ký liên tục từ 30 video QIPEDC, lỗi theo đợt 15 frame (0,5 s): tay NaN, tay văng xa, cả người co về một
điểm, mất pose, và tay lệch nhẹ. Loại cuối vẫn hợp lệ theo schema nên cổng không thể thấy. Bước chuẩn hóa của mô hình vẫn tự
điền 0 cho frame NaN hoặc vượt giới hạn (lớp bảo vệ thứ hai, có cả khi tắt cổng), nên chênh lệch bật/tắt có thể nhỏ.
Đã chạy dò một lần với mức lỗi nhẹ hơn (đợt 5 frame, tối đa 20%): bật hay tắt đều nhận đúng 100%, không phân biệt được. Vì vậy mức
lỗi được tăng, rồi chạy dò lần hai (một lượt 30 video): nhận đúng tụt còn 80% ở mức 30% frame lỗi và 60% ở mức 50%, nhưng **bật và
tắt vẫn giống hệt nhau**. Lý do là lớp bảo vệ thứ hai ở trên. Dự đoán trước khi đánh giá: cổng keypoint không đổi độ đúng của nhận
dạng, ích lợi của nó là log và cảnh báo. Seed đánh giá (7201, 7202) khác seed chạy dò; kết quả ra sao báo cáo đúng như vậy.

## 5. Thí nghiệm C: cổng phát hành, canary, rollback

- **Seed mới (7001, 7002, 7003).** Các điều kiện thêm của quy tắc rollback được hiệu chỉnh trên các vòng chạy GĐ6, nên số của GĐ6
  không dùng làm kết quả đánh giá. Script từ chối seed 0–999. **Chỉ báo cáo số của lần chạy này**, và không sửa ngưỡng sau khi xem
  kết quả. Nếu phải sửa thì chạy lại với seed khác.
- Seed quyết định video nào được phát ở phiên nào. Mã phiên (quyết định phiên nào vào canary) là ngẫu nhiên ở mỗi lần chạy.
- **Phần 1, cổng phát hành:** chấm cả 5 canary, rồi dựng máy chủ có cổng và đặt router 100% vào canary.
- **Phần 2, rollback:** bỏ cổng, cho canary lỗi vào thật, 3 vòng mỗi kịch bản (A/A và bốn kịch bản).
- **Kịch bản (b) với LLM thật** gọi LLM bằng prompt bỏ ví dụ thật. Bảng C3 thay cho giả định 40% của mock. Nếu LLM thật không cần
  ví dụ thì (b) **không** bị rollback, và đó là kết quả đúng, không phải lỗi của quy tắc.
- **Canary 50% thay vì 10% khi chạy LLM thật.** Cần 100 câu mỗi bên; ở 10% phải chờ khoảng 25 phút mỗi vòng. Hệ quả: *số phiên bị
  ảnh hưởng* không so được với GĐ6. Muốn 10% thì thêm `--canary-percent 10`.
- Sau khi chạy, ước lượng tỷ lệ rollback nhầm trên lưu lượng mới:
  `python -m tools.canary_aa_permute --raw-dir logs/exp_c_raw/<lần chạy> --no-docs` (thêm `--gloss` cho ngưỡng thứ tư).

## 6. Chạy

Trước tiên kiểm tra máy: `python -m tools.gd7_preflight` liệt kê điều còn thiếu (thư viện, `.env`, gói nhận dạng, video và
keypoint QIPEDC) kèm lệnh sửa, không gọi LLM và không in khóa. Thêm `--for a` nếu chỉ chạy A (A không cần gói hay video).
Sau đó `python -m backend.llm_ping` phải thành công, rồi đặt `MOCK_LLM=false` trong `.env`.

```powershell
python -m tools.gd7_preflight                       # mọi dòng phải là ✅
python -m experiments.exp_a_retry --plan            # xem trước số lần gọi
python -m experiments.exp_a_retry --limit 5         # chạy thử 40 lượt (5 câu × 8 ô), xem lỗi và chi phí thật
python -m experiments.exp_a_retry
python -m experiments.exp_b_tool_validation
python -m experiments.exp_c_canary                  # cần video QIPEDC; không dùng máy làm việc khác (đo độ trễ)

python -m experiments.report --a experiments/results/exp_a_retry_<...>.json `
                             --b experiments/results/exp_b_tool_validation_<...>.json `
                             --c experiments/results/exp_c_canary_<...>.json     # -> docs/gd7/results.md + biểu đồ
```

Ước lượng số lần gọi LLM (`--plan`):

| | ít nhất | dự kiến | nhiều nhất | hạn mức mặc định |
|---|---|---|---|---|
| A | 864 | tùy tỷ lệ lỗi | 2 376 | 2 376 |
| B | 219 | khoảng 675 | 1 332 | 1 332 |
| C (3 vòng, canary 50%) | | khoảng 5 600, 1 giờ 40 phút | 17 600, 5 giờ | khoảng 8 300 |

Mỗi lần gọi khoảng 220 token đầu vào nếu tính 4 ký tự/token. Tiếng Việt thường tốn token hơn, có thể gấp đôi. Nên xem số token
thật ở lần chạy thử rồi mới chạy đủ. C tốn nhất vì A/A phải chạy hết giờ; giảm bằng `--rounds` hoặc `--only`.

## 7. Giới hạn biết trước

- Bộ câu là tổng hợp, chưa phải câu do người ký tạo ra.
- "Chấm chặt" là luật tự động (đủ gloss, không có từ bị cấm suy diễn), không phải người đánh giá câu có tự nhiên hay đúng nghĩa không.
- Phần keypoint của B và lưu lượng của C dùng 30 video QIPEDC mà gói stable đã học: chỉ so bật với tắt, canary với stable, không
  dùng làm độ chính xác của hệ thống.
- C chạy 3 vòng mỗi kịch bản: "3/3" chỉ cho khoảng tin cậy 95% từ 44% trở lên.
