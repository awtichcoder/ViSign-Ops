# GĐ7: thí nghiệm A, B, C

**Trạng thái: đã chuẩn bị, CHƯA chạy với LLM thật, chưa có kết quả nào.** Thư mục này mới có thiết kế, cách chạy và
[mẫu bảng, biểu đồ](templates/README.md). Mọi script đã được thử trọn đường ống bằng LLM mock; số mock không được lưu ở đây.

| thí nghiệm | câu hỏi | script |
|---|---|---|
| A | Retry và mức xác thực đổi tỷ lệ câu hợp lệ, độ trễ, chi phí ra sao? | `experiments/exp_a_retry.py` |
| B | Xác thực đầu ra công cụ (gloss, keypoint) chặn được gì, và mất gì? | `experiments/exp_b_tool_validation.py` |
| C | Cổng phát hành và rollback có bắt được canary kém, có báo nhầm không? | `experiments/exp_c_canary.py` |

**Quy tắc phân tích đã chốt trước khi chạy:** [ke_hoach_phan_tich.md](ke_hoach_phan_tich.md) (2026-12-12). File này mô tả thiết kế và
cách chạy; nếu hai file khác nhau thì kế hoạch phân tích là bản đúng.

Các file khác: [uoc_tinh_chi_phi.md](uoc_tinh_chi_phi.md) (token và chi phí), [gate_aa.md](gate_aa.md) (A/A cho cổng phát hành và cỡ mẫu cần có).

## 1. Quy tắc chung

- Script **từ chối chạy khi `MOCK_LLM=true`**, trừ khi có `--allow-mock`. Kết quả mock mang hậu tố `_MOCK`, có dòng cảnh báo,
  không được commit, và `experiments.report` từ chối đưa chúng vào thư mục này. Mock luôn dùng seed chạy dò.
- **Ngân sách.** Với LLM thật, `--budget-usd` là bắt buộc và model phải có giá (trong `monitoring.toml` hoặc `LLM_PRICE_*`). Trước mỗi
  lần gọi, script giữ chỗ cho chi phí lớn nhất của lần gọi đó; không đủ thì dừng. Ngân sách tính cho cả lần chạy, gồm các đoạn trước
  khi bị dừng. Chi phí tính từ token endpoint báo về; lần gọi quá thời gian chờ không có số token, nên hóa đơn có thể cao hơn một chút.
- **Giới hạn tốc độ.** `--rpm`, mặc định 60 lần gọi mỗi phút (C: 240, vì 8 phiên chạy theo thời gian thật). Lỗi mạng hoặc quá tải: chờ
  5, 20, 60, 180 giây rồi gọi lại; hết lượt chờ thì dừng.
- **Tự tiếp tục.** Bị dừng vì bất cứ lý do gì thì chạy lại **cùng lệnh**: script tìm lần chạy dở có cùng thiết lập và làm phần còn thiếu.
  Muốn bỏ và chạy mới: `--fresh`.
- `--plan` in số lần gọi và token ước lượng mà không gọi LLM. `--max-calls` là hạn mức số lần gọi của đoạn chạy này.
- Chỉ chuỗi gloss dạng văn bản được gửi lên LLM. Cache ghép câu tắt trong cả ba thí nghiệm.

## 2. Bộ câu cố định

[`experiments/sequences/gloss_sequences_v1.json`](../../experiments/sequences/gloss_sequences_v1.json), sinh bởi
`experiments/gloss_sequences.py` (seed 20261212; `--check` kiểm tra file khớp với code):

- 120 chuỗi từ 31 từ: 12 câu 1 gloss, và 27 câu cho mỗi độ dài 2, 3, 4, 5. Mỗi từ xuất hiện 11–23 lần;
- khoảng một nửa theo mẫu câu hợp lý, một nửa là gloss ngẫu nhiên (khó, có thể không thành câu tự nhiên);
- 40 chuỗi có 1–2 gloss độ tin cậy thấp (0,30–0,59, dưới ngưỡng "không chắc" 0,6).

Cổng phát hành dùng bộ riêng, [`gloss_sequences_v2.json`](../../experiments/sequences/gloss_sequences_v2.json): 1 200 chuỗi dài 2–5 gloss
(seed 20261213), không trùng câu nào của v1. Cổng lấy 300 chuỗi đầu (`first_pass_n`); mọi đoạn đầu chia hết cho 4 đều cân bằng độ dài.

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
- So từng cặp trên cùng câu bằng McNemar chính xác, 6 phép so, hiệu chỉnh Holm.
- Nhiệt độ đang là 0 (`LLM_TEMPERATURE`), nhưng model suy luận có thể từ chối tham số này; khi đó client bỏ nó đi. Gửi lại y nguyên có
  tác dụng hay không là một phần của điều cần đo.

## 4. Thí nghiệm B: bật/tắt xác thực đầu ra công cụ

Hai điều kiện: **thường** (không bơm lỗi) và **bơm lỗi** 5%, 20%. Xác thực đầu ra LLM luôn bật như khi chạy thật: thí nghiệm chỉ thay
cổng xác thực **công cụ**. Bảng loại lỗi và cách bơm: [kế hoạch phân tích, mục 4](ke_hoach_phan_tich.md#4-thí-nghiệm-b-bậttắt-xác-thực-đầu-ra-công-cụ).

- **Gloss:** 120 câu × 2 lần bơm. Lỗi: nhãn ngoài từ điển, confidence ngoài [0, 1], cửa sổ đảo.
- **Keypoint:** luồng ký 300 lượt từ 30 video QIPEDC, đi trọn từ keypoint tới câu. Lỗi theo đợt 15 frame: sai số chiều, NaN, tọa độ
  ngoài khung, timestamp lùi.
- **Đo trên từng câu:** lỗi ở bước ghép câu, fallback, câu sai, ghép câu ném lỗi. Riêng "câu sai" tính cả câu **thiếu** gloss: cổng bỏ gloss
  lỗi chứ không sửa, nên cái giá đó phải được tính.
- Với cửa sổ đảo, gloss vẫn đúng. Tắt xác thực giữ được gloss đó, bật thì mất.

**Kết quả chạy dò ở điều kiện thường và với thiết kế cũ** (không có LLM, chỉ đo nhận dạng): bật và tắt cho kết quả giống hệt nhau, kể cả khi
30–50% frame bị lỗi. Lý do: bước chuẩn hóa của mô hình tự điền 0 cho frame NaN hoặc vượt giới hạn, tức là đã có lớp bảo vệ thứ hai.
Thiết kế mới thêm hai loại lỗi mà lớp đó không che được: sai số chiều và timestamp lùi.

## 5. Thí nghiệm C: cổng phát hành, canary, rollback

- **Seed mới (7001, 7002, 7003).** Các điều kiện thêm của quy tắc rollback được hiệu chỉnh trên các vòng chạy GĐ6, nên số của GĐ6
  không dùng làm kết quả đánh giá. Script từ chối seed 0–999. **Chỉ báo cáo số của lần chạy này**, và không sửa ngưỡng sau khi xem
  kết quả. Nếu phải sửa thì chạy lại với seed khác.
- Seed quyết định video nào được phát ở phiên nào. Mã phiên (quyết định phiên nào vào canary) là ngẫu nhiên ở mỗi lần chạy.
- **Phần 1, cổng phát hành:** chấm cả 5 canary, rồi dựng máy chủ có cổng và đặt router 100% vào canary.
- **Phần 2, rollback:** bỏ cổng, cho canary lỗi vào thật, 3 vòng mỗi kịch bản (A/A và bốn kịch bản).
- **Kịch bản (b) với LLM thật** gọi LLM bằng prompt bỏ ví dụ thật. Bảng C3 thay cho giả định 40% của mock. Nếu LLM thật không cần
  ví dụ thì (b) **không** bị rollback, và đó là kết quả đúng, không phải lỗi của quy tắc.
- **Canary 50%.** Với LLM thật cần 100 câu mỗi bên mới xét ngưỡng theo câu. Chỉ số chính là **số câu** và **thời gian** tới lúc phát hiện.
  Số phiên bị ảnh hưởng ở canary 10% được tính quy đổi và ghi rõ là ước tính.
- Sau khi chạy, ước lượng tỷ lệ rollback nhầm trên lưu lượng mới:
  `python -m tools.canary_aa_permute --raw-dir logs/exp_c_raw/<lần chạy> --no-docs` (thêm `--gloss` cho ngưỡng thứ tư).

## 6. Chạy

**Bước 0, kiểm tra máy:** `python -m tools.gd7_preflight` liệt kê điều còn thiếu (thư viện, `.env`, gói nhận dạng, video và
keypoint QIPEDC) kèm lệnh sửa, không gọi LLM và không in khóa. Thêm `--for a` nếu chỉ chạy A (A không cần gói hay video).

**Bước 1, `.env`** (tự sửa, không gửi khóa cho ai). Model hiện chọn luôn suy luận trước khi trả lời, và token suy luận tính vào
`LLM_MAX_TOKENS`; mức mặc định 150 sẽ cắt mất câu trả lời. Đề nghị:

```
LLM_REASONING_EFFORT=low
LLM_MAX_TOKENS=2000
```

**Bước 2, thử kết nối:** `python -m backend.llm_ping --max-tokens-param max_completion_tokens --max-tokens 500`. Thành công thì đặt
`MOCK_LLM=false` và chạy lại `python -m tools.gd7_preflight` (mọi dòng phải là ✅).

**Bước 3, chạy thử và ước tính lại** bằng token đo được (câu chạy thử nằm ngoài bộ đánh giá):

```powershell
python -m experiments.exp_a_retry --pilot --budget-usd 1
python -m experiments.estimate --measured experiments/results/exp_a_retry_<...>_ledger.jsonl
```

**Bước 4, chạy đủ.** Bị dừng thì chạy lại đúng lệnh đó.

```powershell
python -m experiments.exp_a_retry --budget-usd 6
python -m experiments.exp_b_tool_validation --budget-usd 6
python -m experiments.exp_c_canary --budget-usd 40      # cần video QIPEDC; không dùng máy làm việc khác (đo độ trễ)

python -m experiments.report --a experiments/results/exp_a_retry_<...>.json `
                             --b experiments/results/exp_b_tool_validation_<...>.json `
                             --c experiments/results/exp_c_canary_<...>.json     # -> docs/gd7/results.md + biểu đồ
```

Số lần gọi, token và chi phí: [uoc_tinh_chi_phi.md](uoc_tinh_chi_phi.md). C tốn nhất vì A/A phải chạy hết giờ.

## 7. Giới hạn biết trước

- Bộ câu là tổng hợp, chưa phải câu do người ký tạo ra.
- "Chấm chặt" là luật tự động (đủ gloss, không có từ bị cấm suy diễn), không phải người đánh giá câu có tự nhiên hay đúng nghĩa không.
- Phần keypoint của B và lưu lượng của C dùng 30 video QIPEDC mà gói stable đã học: chỉ so bật với tắt, canary với stable, không
  dùng làm độ chính xác của hệ thống.
- C chạy 3 vòng mỗi kịch bản: "3/3" chỉ cho khoảng tin cậy 95% từ 44% trở lên.
