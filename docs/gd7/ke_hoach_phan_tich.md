# Kế hoạch phân tích đăng ký trước, GĐ7

**Ngày chốt: 2026-12-12, trước khi gọi LLM thật lần nào.** Commit chứa file này là bằng chứng thời điểm. Mọi thay đổi sau ngày này
phải ghi vào mục 7 kèm lý do, không sửa đè lên nội dung cũ.

## 1. Quy tắc chung

- **Dữ liệu nào được báo cáo.** Chỉ lần chạy đầy đủ đầu tiên với LLM thật của mỗi thí nghiệm. Lần chạy thử (`--pilot`) và mọi kết quả
  mock không được dùng làm kết quả; `experiments.report` từ chối cả hai.
- **Seed.** Seed đánh giá chưa từng được chạy, kể cả với mock: mock luôn dùng seed chạy dò riêng.

| | seed đánh giá | seed chạy dò / mock |
|---|---|---|
| A, thứ tự chạy | 7001 | dùng câu khác (8 câu cuối của bộ v2) |
| B, lỗi gloss / lỗi keypoint | 7301 / 7401 | 7351 / 7451 |
| C, vòng 1–3 | 7001–7003 | 7501–7503 |
| cổng, A/A bằng mock | – | 8001 trở lên |

- **C dùng seed để chọn video của từng phiên.** Mã phiên, và do đó phiên nào vào canary, là ngẫu nhiên ở mỗi lần chạy.
- **Dừng giữa chừng** (hết ngân sách, mất mạng, tắt máy): chạy lại cùng lệnh thì làm tiếp phần còn thiếu. Đơn vị đang dở (một câu ở A,
  B; một vòng ở C) bị bỏ và làm lại. Không được dừng hay chạy thêm vì đã nhìn thấy kết quả.
- **Lỗi mạng và quá tải** không phải điều cần đo ở A, B và cổng: chờ rồi gọi lại, thời gian chờ không tính vào độ trễ, số lần được báo
  cáo. Ở C, lỗi mạng đi vào đường fallback như khi chạy thật.
- **Khoảng tin cậy** 95%: Wilson cho một tỷ lệ; Tango và bootstrap theo video cho hiệu ghép cặp ở cổng.
- Không sửa ngưỡng sau khi xem kết quả. Nếu phải sửa: ghi vào mục 7 và chạy lại bằng seed khác.

## 2. Cổng phát hành: kiểm định không thua kém

Thay cho điều kiện tuyệt đối cũ ("không thấp hơn / không cao hơn stable"). Hai phiên bản được chấm trên cùng câu, cùng cửa sổ, cùng lượt ký.

| chỉ số | chặn khi (cận 95% **một phía** của canary − stable) | biên | cỡ mẫu |
|---|---|---|---|
| accuracy, macro-F1 | cận dưới < −X | **X = 2 điểm %, tạm thời** | 1200 cửa sổ từ 30 video |
| pass schema lần đầu (khi đổi prompt hoặc schema) | cận dưới < −3 | 3 điểm % | 300 chuỗi gloss mỗi bên (bộ v2) |
| gloss phát nhầm trên 100 từ | cận trên > +1 | 1 điểm % | 300 lượt ký |

- **Cận nào được dùng.** Cận điểm của Tango cho tỷ lệ ghép cặp, và bootstrap chọn lại **video** (nhiều cửa sổ cắt từ một video không độc
  lập). Cổng lấy cận bất lợi hơn cho canary. Riêng bootstrap thì không đủ: khi hai bên giống hệt nhau, nó cho sai số bằng 0.
- **Vì sao 300 lượt ký.** Dù không có lần phát nhầm nào, cận trên với n lượt ký là khoảng 2,7/(n + 2,7). Với 60 lượt như trước, cận là
  4,3%, nên ngay cả canary giống hệt stable cũng bị chặn. Cần ít nhất khoảng 270 lượt để cận dưới 1%.
- **X sẽ được đặt lại khi có tập test Multi-VSL**, theo khoảng tin cậy bootstrap của accuracy stable: X = nửa bề rộng khoảng 95%
  (`python -m tools.release_gate --suggest-x`). Giá trị cũ và mới đều nằm trong `[[gate.max_drop_history]]` của `releases.toml`; đổi X mà
  không ghi lịch sử thì cấu hình báo lỗi. Hiện chưa dùng được cách này: stable đúng 100% trên QIPEDC (dữ liệu nó đã học) nên khoảng có bề rộng 0.

| ngày | X | lý do |
|---|---|---|
| 2026-12-12 | 2 điểm % | tạm thời, chưa có tập test người ký lạ |

**Chặn nhầm khi hai bên tốt như nhau** (A/A với mock, seed mới; chi tiết và bảng cỡ mẫu: [gate_aa.md](gate_aa.md)). Cổng đầy đủ với canary
giống hệt stable và mock sai lần đầu 5%: đạt 3/5 seed, hai lần bị chặn đều do điều kiện pass schema. Riêng điều kiện đó, 200 lần lặp mỗi mức:

| tỷ lệ sai lần đầu của cả hai bên | chặn nhầm với 300 chuỗi, biên 3 | số chuỗi cần để chặn nhầm ≤ 20%, biên 3 | nếu biên 5 |
|---|---|---|---|
| 0% | 0% | 300 | 300 |
| 2% | 20% | 350 | 150 |
| 5% | 45% | 700 | 300 |
| 10% | 68% | 1 300 | 500 |
| 20% | 76% | 2 200 | 850 |

(Ba cột sau giả định lỗi hai bên độc lập, là trường hợp xấu nhất.) Đổi lại, canary kém thật từ 5 điểm trở lên bị chặn ít nhất 99% số lần.

**Đề xuất, CHỜ DUYỆT, chưa áp dụng:** giữ biên 3 điểm, và chọn cỡ mẫu theo tỷ lệ sai lần đầu của stable đo được ở thí nghiệm A, **trước khi** chấm
canary nào bằng LLM thật: sai tới 2% → 350 chuỗi; tới 5% → 700; trên 5% → 1 200 (mức tối đa của bộ v2). Lý do: nới biên lên 5 điểm thì rẻ hơn nhưng
cho phép prompt mới kém thật gần 5 điểm đi qua; thêm chuỗi gloss chỉ tốn thêm tiền gọi LLM. Nếu stable sai trên 10% thì 1 200 chuỗi cũng không đủ, và khi đó
nên sửa prompt hoặc xem lại biên. Chưa duyệt thì cổng dùng 300 chuỗi.

Hai giới hạn tương tự, chưa cần xử lý ngay:
- **X = 2 điểm** với một mô hình khác nhưng tốt như nhau, cùng sai 10%: chặn nhầm 81% nếu tập test có 150 mẫu, 20% nếu có 1 500 mẫu. Đây là lý do phải đặt
  lại X khi biết cỡ tập test Multi-VSL.
- **Biên phát nhầm 1 trên 100 từ** hoạt động tốt khi cả hai bên gần như không phát nhầm. Nếu cả hai cùng phát nhầm 1 trên 100 từ thì 300 lượt ký chặn nhầm 72%.

## 3. Thí nghiệm A: retry và mức xác thực

- **Đơn vị:** câu. 108 câu cố định của bộ v1 (2–5 gloss), mỗi câu chạy đủ 8 ô (4 cách retry × 2 mức xác thực), một lần mỗi ô.
- **Chỉ số chính:** câu hợp lệ khi chấm chặt, tức câu do LLM viết và đạt `format+semantic`, bất kể ô đó dùng mức nào.
- **So sánh chính:** không retry → retry 1 → retry 3 → retry 3 kèm báo lỗi, ở từng mức xác thực. McNemar chính xác trên cùng câu, 6 phép
  so, hiệu chỉnh Holm, mức ý nghĩa 0,05.
- **Chỉ số phụ, chỉ mô tả:** câu sai lọt qua, pass lần đầu, fallback, số lần gọi, token, chi phí, độ trễ p50 và p95.
- **Dự đoán:** kèm báo lỗi tốt hơn gửi lại y nguyên; mức `format` để lọt câu sai về nghĩa.

## 4. Thí nghiệm B: bật/tắt xác thực đầu ra công cụ

Hai điều kiện, cả hai đều được báo cáo:

1. **Thường (không bơm lỗi).** Kết quả chạy dò cho thấy bật và tắt **giống hệt nhau**: công cụ thật hầu như không sinh đầu ra sai schema, và bước
   chuẩn hóa của mô hình đã tự loại frame NaN hoặc vượt giới hạn. Dự đoán lần đánh giá cũng vậy, và báo cáo đúng như thế.
2. **Bơm lỗi công cụ, 5% và 20%.** Tỷ lệ 20% chứa mọi lỗi của tỷ lệ 5%.

| công cụ | lỗi bơm | cách bơm |
|---|---|---|
| keypoint | sai số chiều | một bàn tay hoặc thân thiếu một điểm |
| | NaN | mọi tọa độ tay (không có tay thì thân) là NaN |
| | tọa độ ngoài khung | tay văng ngang 1,2–3 lần bề rộng ảnh |
| | timestamp lùi | mốc của frame lùi 0,5–1,5 s |
| gloss | nhãn ngoài từ điển | `đồ uống`, `cảm ơn`, `trường học` |
| | confidence ngoài [0, 1] | nửa số lần 1,1–3,0, nửa số lần −1,0 đến −0,1 |
| | cửa sổ đảo | đổi chỗ đầu và cuối; gloss vẫn **đúng** |

- **Phần gloss:** 120 câu × 2 lần bơm khác nhau, mỗi gloss bị thay độc lập với xác suất đã cho.
- **Phần keypoint:** luồng 300 lượt ký (30 video QIPEDC × 10 lượt, có biến đổi hình học), lỗi theo đợt 15 frame liền, loại lỗi chọn ngẫu nhiên
  theo đợt. Gloss nhận được gom thành 86 câu theo ranh giới biết trước rồi ghép câu.
- **Đo trên từng câu:** lỗi ở bước ghép câu (một lần thử bị loại hoặc ném lỗi), fallback, câu sai, ghép câu ném lỗi (crash). Phần keypoint
  thêm số frame ném lỗi và tỷ lệ nhận đúng gloss. "Câu sai" = khác chuỗi đã ký ở bất kỳ điểm nào, **kể cả thiếu gloss**.
- **So sánh chính:** tỷ lệ câu sai, bật so với tắt, ở mức 20%; một phép cho gloss, một phép cho keypoint. McNemar chính xác, Bonferroni: p < 0,025.
  Các chỉ số khác và mức 5% là phụ, báo cáo p chưa hiệu chỉnh.
- **Dự đoán:** bật xác thực gần như hết lỗi lọt tới người dùng và hết crash, nhưng **không chắc giảm câu sai**: cổng bỏ gloss lỗi chứ không
  sửa được, và bỏ luôn gloss đúng có cửa sổ đảo.
- **Thay đổi đi kèm, làm trước khi chạy:** cổng keypoint trước đây không kiểm mốc thời gian. Đã thêm kiểm tra "mốc phải tăng" cho luồng live, vì
  nếu không thì "bật" và "tắt" không khác nhau ở loại lỗi này. Khi chạy thật, pipeline đã tự sửa mốc trước cổng nên lỗi này chỉ xuất hiện khi bơm.
- Xác thực đầu ra LLM luôn bật (retry 3 kèm báo lỗi). Đầu vào LLM giống hệt nhau dùng chung một lần gọi.

## 5. Thí nghiệm C: cổng, canary, rollback

- Canary **50%** số phiên, 3 vòng mỗi kịch bản (A/A, (a), (b), (c), (d)), bỏ qua cổng để thử rollback; phần cổng chạy riêng cho cả 5 canary.
- **Chỉ số chính:** số câu gọi LLM của canary từ lúc bật tới lúc phát hiện, và thời gian tới lúc phát hiện. Báo cáo trung vị, nhỏ nhất, lớn nhất.
- **A/A:** số vòng rollback nhầm trên 3, kèm khoảng tin cậy. Ba vòng không đủ để ước lượng tỷ lệ này, nên kèm phép đo bằng hoán vị trên lưu lượng đã ghi.
- **Kịch bản (b)** dùng LLM thật với prompt bỏ ví dụ. Nếu LLM thật không cần ví dụ thì (b) không bị chặn và không rollback: đó là kết quả
  đúng, không phải lỗi của quy tắc. Giả định 40% của mock không được dùng.
- **Với (a) và (d)**, rollback dựa trên số frame chứ không phải số câu, nên chỉ số chính là thời gian; số câu vẫn báo cáo để tham khảo
  (mô hình kém ở (a) gần như không tạo ra câu nào).
- **Số phiên bị ảnh hưởng ở canary 10% chỉ là số quy đổi, ghi rõ là ước tính.** Cách tính: mô phỏng các phiên nối nhau trên 8 luồng, mỗi phiên
  vào canary với xác suất 10%, câu đến với tốc độ đã đo ở vòng đó, và phát hiện khi phía canary đủ cùng số câu. Báo cáo trung vị và khoảng
  5–95%. Nếu ở canary 50% chính stable là bên đủ mẫu sau cùng thì chỉ tính mức tối thiểu 100 câu.
- **Đã thử cách quy đổi bằng mock** (canary 50%, seed chạy dò; 4 vòng hoàn tất, 3 vòng (b) và 1 vòng (c)). Số phiên ước tính ở 10% là 8–9, GĐ6 đo thật
  được 5–9. Thời gian ước tính có trung vị 271–330 s, khoảng 5–95% là 149–543 s; GĐ6 đo được 128–195 s, tức là nằm ở đầu nhanh. Gán lại nhãn
  canary ngẫu nhiên 10% trên lưu lượng A/A đã ghi cho cùng kết quả với mô phỏng (trung vị 293–317 s), nên các vòng GĐ6 nhanh là do tình cờ có
  nhiều phiên canary (12–20% số frame thay vì 10%).

## 6. Cấu hình LLM

Ghi cùng kết quả: model, prompt, mức suy luận, `LLM_MAX_TOKENS`, nhiệt độ. Model trong `.env` là loại luôn suy luận trước khi trả lời, nên:

- token suy luận tính vào đầu ra và vào `LLM_MAX_TOKENS`. Mức mặc định 150 của dự án sẽ cắt mất câu trả lời. **Đề nghị** `LLM_MAX_TOKENS=2000` và
  `LLM_REASONING_EFFORT=low`. Script dừng sau 5 câu trả lời liên tiếp bị cắt;
- model loại này có thể từ chối `temperature`. Khi đó client bỏ tham số này, và "nhiệt độ 0" không còn đúng: hai lần gọi giống nhau có thể
  cho câu khác nhau. "Gửi lại y nguyên" ở thí nghiệm A vì vậy có thể có tác dụng.

Độ trễ của model suy luận có thể vượt ngưỡng cảnh báo 1,5 s của hệ thống. Điều đó được báo cáo, không làm thay đổi kế hoạch.

Ngân sách và số lần gọi dự kiến: [uoc_tinh_chi_phi.md](uoc_tinh_chi_phi.md).

## 7. Thay đổi sau ngày chốt

| ngày | thay đổi | lý do | đã thấy kết quả nào chưa |
|---|---|---|---|
| 2026-12-17 | Không đổi nội dung kế hoạch. File viết ngày 12/12 nhưng chỉ được commit ngày 17/12, khi ghép với `main`; `tools.gd7_preflight` kiểm thêm bộ chuỗi v2 và giá model. | Phần việc ngày 12/12 nằm trên máy, chưa commit, trong khi `main` có thêm việc làm trên cloud. | Chưa: đến lúc commit, chưa có lần gọi LLM thật nào (`logs/` không có bản ghi `llm_backend: real`, chưa có `experiments/results/`). |
