# Nguồn dữ liệu và định dạng keypoint

## 1. Các nguồn

| Nguồn | Nội dung | Giấy phép | Vai trò trong đồ án |
|---|---|---|---|
| **VOYA_VSL**: [Kateht/VOYA_VSL](https://huggingface.co/datasets/Kateht/VOYA_VSL) | Keypoint MediaPipe, 161 lớp (`class_0001..0161`), mỗi lớp 1001 chuỗi `(60, 1605)`, ~350 MB/lớp (~56 GB tổng) | MIT | Thử nhanh pipeline và kiến trúc mô hình; có thể tiền huấn luyện. **Không có lớp nào trùng 30 từ mục tiêu** (161 lớp đầu là địa danh, tên nước, cảm xúc…) |
| **QIPEDC**: [qipedc.moet.gov.vn](https://qipedc.moet.gov.vn) | Từ điển ngôn ngữ ký hiệu Việt Nam ("Video 4000 từ", dự án QIPEDC của Bộ GD&ĐT): 4362 video, mã `D…`/`W…`, hậu tố B/N/T = biến thể Bắc/Nam/Trung | theo trang nguồn (chỉ dùng tra cứu, không phân phối lại video) | **Video tham chiếu chính thức**: mỗi gloss một video miền Nam để người tham gia ký đúng chuẩn; keypoint trích từ đó dùng làm tập test "người lạ" |
| **SignConnect**: [Lakeserl/SignConnect](https://huggingface.co/datasets/Lakeserl/SignConnect) | Bản sao 4362 video QIPEDC trên Hugging Face, cùng tên file | MIT | Nguồn dự phòng khi QIPEDC không phản hồi (`download_references` tự chuyển) |
| **Tự quay** | 30 từ × 30–50 mẫu × 3–5 người, 2.67 s/mẫu (nội suy về 80 frame) | dữ liệu riêng, có phiếu đồng ý | **Nguồn huấn luyện chính** |

Trích dẫn VOYA_VSL (theo trang dataset):
```
@misc{voya_vsl_2025,
  author = {Kateht et al.}, title = {VOYA Vietnamese Sign Language Dataset},
  year = {2025}, publisher = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/Kateht/VOYA_VSL}}
}
```
QIPEDC: Dự án Nâng cao chất lượng giáo dục cho người khuyết tật (QIPEDC), Bộ Giáo dục và Đào tạo,
*Từ điển ngôn ngữ ký hiệu Việt Nam*, https://qipedc.moet.gov.vn/dictionary (truy cập 06/12/2026).
SignConnect: Lakeserl, *SignConnect: Vietnamese Sign Language Dataset* (Hugging Face, 2025).
Ghi cả ba nguồn trong mục tài liệu tham khảo của báo cáo.

## 2. Từ điển 30 từ (biến thể miền Nam)

Chính sách: **một biến thể duy nhất, miền Nam (TP.HCM)** cho toàn bộ dữ liệu.
- Mã QIPEDC có hậu tố `N`: lấy đúng video miền Nam (`region = "nam"`), **9 từ**.
- Mã không hậu tố: QIPEDC chỉ có **một video và không ghi vùng miền** (`region = "khong_ghi"`), **21 từ**.
  Người ký miền Nam xác nhận cách ký ở cột cuối bảng dưới (điền khi quay). Nếu cách ký địa phương
  khác video, ghi chú lại, **không tự đổi động tác**; nhóm sẽ quyết định giữ hay thay từ.
- Mã `B`/`T` bị `QipedcRef` (backend/vocab.py) **từ chối khi nạp từ điển**, nên không thể lỡ dùng.
- Kiểm chứng hậu tố: nhãn VOYA_VSL ghi "(bắc)/(nam)/(trung)" theo đúng thứ tự `D0001B/N/T`.
- `download_references` đối chiếu `qipedc.word` với danh mục trực tuyến của QIPEDC
  (API `/dictionary/getAll`) mỗi lần tải; lệch là báo lỗi.

| id | gloss | nhóm | mã QIPEDC | tên mục QIPEDC | vùng | đoạn ký (s) | xác nhận bởi người ký miền Nam |
|---|---|---|---|---|---|---|---|
| 0 | chào | chào hỏi | W00489 | chào | không ghi | 1.90 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 1 | vui mừng | chào hỏi | W03889N | vui mừng | Nam | 1.87 | không cần (QIPEDC ghi Nam) |
| 2 | xin lỗi | chào hỏi | W03990 | xin lỗi | không ghi | 2.97 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 3 | tạm biệt | chào hỏi | W03075 | tạm biệt | không ghi | 2.10 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 4 | chúng tôi | đại từ | D0134 | chúng tôi (đại từ) | không ghi | 2.17 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 5 | bạn | đại từ | W00110N | bạn | Nam | 1.83 | không cần (QIPEDC ghi Nam) |
| 6 | bố | gia đình | W00325 | bố | không ghi | 1.46 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 7 | mẹ | gia đình | W02110 | má (giống: mẹ) | không ghi | 1.47 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 8 | ông bà | gia đình | D0151N | ông bà | Nam | 2.47 | không cần (QIPEDC ghi Nam) |
| 9 | chị | gia đình | W00570N | chị | Nam | 2.00 | không cần (QIPEDC ghi Nam) |
| 10 | em trai | gia đình | W01352N | em trai | Nam | 1.64 | không cần (QIPEDC ghi Nam) |
| 11 | đồ ăn | ăn uống | D0444 | đồ ăn | không ghi | 2.07 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 12 | làm việc | hành động | W01928 | làm việc | không ghi | 1.33 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 13 | đi | hành động | W01190 | đi | không ghi | 1.30 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 14 | đi học | hành động | W01191 | đi học | không ghi | 1.87 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 15 | giúp đỡ | hành động | W01497N | giúp đỡ | Nam | 1.70 | không cần (QIPEDC ghi Nam) |
| 16 | hiểu | hành động | W01591N | hiểu | Nam | 1.57 | không cần (QIPEDC ghi Nam) |
| 17 | sức khỏe | trạng thái | W03043 | sức khỏe | không ghi | 2.14 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 18 | tháng | thời gian | W03167N | tháng | Nam | 2.77 | không cần (QIPEDC ghi Nam) |
| 19 | không | số đếm | D0529 | 0 (số không) | không ghi | 1.64 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 20 | một | số đếm | D0530 | 1 | không ghi | 1.67 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 21 | hai | số đếm | D0531 | 2 | không ghi | 1.67 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 22 | ba | số đếm | D0532 | 3 | không ghi | 1.70 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 23 | bốn | số đếm | D0533 | 4 | không ghi | 1.77 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 24 | năm | số đếm | D0534 | 5 | không ghi | 1.70 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 25 | sáu | số đếm | D0535N | 6 | Nam | 1.84 | không cần (QIPEDC ghi Nam) |
| 26 | bảy | số đếm | D0536 | 7 | không ghi | 1.64 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 27 | tám | số đếm | D0537 | 8 | không ghi | 1.87 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 28 | chín | số đếm | D0538 | 9 | không ghi | 1.74 | ☐ ________ (mã người ký · ngày · ghi chú) |
| 29 | mười | số đếm | D0539 | 10 | không ghi | 1.57 | ☐ ________ (mã người ký · ngày · ghi chú) |

Gloss "khỏe" đã đổi thành **"sức khỏe"** cho đúng mục QIPEDC W03043. "mẹ" giữ gloss "mẹ",
dù mục QIPEDC W02110 là "má (giống: mẹ)".

### 2.1 Tìm lại từ gốc trước khi dùng từ thay thế (06/12/2026)

8 từ ban đầu (cảm ơn, tôi, anh, em, ăn, uống, học, ngày mai) không có mục riêng trên QIPEDC.
VOYA_VSL chỉ có 161 lớp tải được (địa danh, ngày lễ, món ăn…), không có từ phù hợp.
Bước 1 là tra danh mục QIPEDC (4362 mục, khớp nguyên văn, khớp theo từ, và khớp cả trong
phần mô tả) với các cách viết khác:

| Từ gốc | Cách viết đã tra | Kết quả trên QIPEDC | DTW tới từ gần nhất | Quyết định |
|---|---|---|---|---|
| cảm ơn | "cám ơn", "cảm ơn" | không có (kể cả trong mô tả) | - | dùng **vui mừng** (W03889N) |
| tôi | "mình", "tớ" | không có đại từ "mình"; chỉ có bực mình, giật mình, một mình… | - | dùng **chúng tôi** (D0134) |
| học | "đi học", "học tập" | **đi học** W01191, **học tập** W01670 | đi học: 1.16 (chào); học tập: 1.02 (hiểu) | **dùng lại: đi học**. Hai từ cách nhau 0.76 nên chỉ chọn một; đi học có biên lớn hơn |
| ăn | "ăn cơm" | không có | - | dùng **đồ ăn** (D0444) |
| anh | "anh trai" | không có; "Anh" chỉ là nước Anh | - | dùng **ông bà** (D0151N) |
| em | "em trai" | **em trai** W01352N (Nam) | 1.08 (hiểu) | **dùng lại: em trai** (thay em gái). Sát ngưỡng, cần theo dõi ở GĐ2 |
| ngày mai | "mai" | chỉ có "hoa mai" (D0488), khác nghĩa | - | dùng **tháng** (W03167N) |
| uống | (theo yêu cầu) | - | làm việc: 2.11 (đồ ăn) | thay "đồ uống" bằng **làm việc** (W01928) |

### 2.2 Tiêu chí DTW

`data_collection/compare_signs.py` đo khoảng cách DTW trên chuyển động cánh tay, vị trí cổ tay và
hình dạng bàn tay trong đoạn ký. **Ngưỡng chấp nhận một từ mới: DTW tới mọi từ khác ≥ 1.0.**
Ngưỡng này lớn hơn mọi khoảng cách tới láng giềng gần nhất trong nhóm số đếm (0.66–0.89), tức
một từ mới không được dễ nhầm bằng các cặp số. Các cặp số thì vẫn phải giữ.

Ứng viên bị loại ở các lần chọn trước (DTW < 1.0): cơm ↔ bố 0.69, con trai ↔ hiểu 0.84,
muốn ↔ hiểu 0.89, đợi ↔ hai 0.81, bố mẹ ↔ bố 0.92. "ăn uống" bị loại vì động tác ghép dài khoảng 6 s.

Kết quả với 30 từ cuối cùng ([sign_similarity.md](sign_similarity.md)): trung vị 2.63, nhỏ nhất 0.66.
Mọi cặp dưới 1.0 đều là **số ↔ số**, trừ **bố ↔ hiểu 0.78**.

> **Ngoại lệ có chủ đích:** cặp **bố ↔ hiểu (DTW 0.78)** nằm dưới ngưỡng 1.0 nhưng vẫn được giữ, vì
> cả hai là từ gốc trong đề bài (gia đình và hành động cơ bản) và đã được người dùng xác nhận (06/12/2026).
> Ngưỡng 1.0 chỉ áp dụng khi **chọn từ thay thế**, không dùng để loại từ gốc.
> Ở GĐ2, tỷ lệ nhầm của **bố ↔ hiểu** và **em trai ↔ hiểu** (DTW 1.08, sát ngưỡng) được báo cáo riêng
> theo cả hai chiều (`training/evaluate.py`, `WATCH_PAIRS`; kết quả ở `docs/gd2/`).

### 2.3 Lớp đặc biệt ngoài VSL: "ILY" (ASL "I love you", 07/12/2026)

**ILY là ký hiệu của ASL (American Sign Language), KHÔNG thuộc VSL.** Hình tay: **ngón cái, ngón trỏ, ngón út
duỗi; ngón giữa và ngón áp út gập**. Thêm theo yêu cầu người dùng trước GĐ5, vì ký hiệu này được nhiều người
Việt dùng.

- Trong `vocab.json` (phiên bản 4): `gloss` "ILY", `group` **"asl_extra"** (`category` cũng là "asl_extra"),
  id 30. Id của 30 từ VSL không đổi.
- **Không có mã QIPEDC.** QIPEDC là từ điển VSL. Schema (`backend/vocab.py`) yêu cầu gloss VSL phải có mã QIPEDC
  và gloss asl_extra **không** được gắn mã QIPEDC. Vì vậy ILY không đi qua kiểm tra mã vùng miền (B/N/T) và không
  bị từ chối như mã vùng lạ. Các công cụ tải và trích video QIPEDC bỏ qua ILY (`Vocabulary.with_qipedc`).
- Kết quả đánh giá tách riêng: nhóm `VSL` (30 từ) và nhóm `asl_extra` (ILY) trong `training/evaluate.py`.
  Nhóm "từ thường" chỉ gồm từ VSL.
- **Nguồn video ILY: CHƯA CÓ.** Người dùng sẽ chọn giữa (a) tự quay bằng `data_collection.record`, hoặc
  (b) video có giấy phép rõ ràng (ghi nguồn và giấy phép vào bảng mục 1). Không tự tạo động tác.
- Rủi ro đã thấy trước: hình tay ILY gần bằng hợp của hai hình tay số VSL: **sáu** (cái + út duỗi) và **bảy**
  (cái + trỏ duỗi). Khi có video, phải kiểm tra DTW với các số đếm trước (ngưỡng 1.0, mục 2.2).

### 2.4 Tra QIPEDC: "yêu", "thương", "yêu thương" (07/12/2026, CHƯA thêm vào từ điển)

Danh mục QIPEDC (4362 mục) **không có mục riêng** "yêu", "thương" hay "yêu thương". Các mục gần nghĩa nhất
(mỗi từ lấy biến thể Nam nếu có):

| mã | mục QIPEDC | từ loại | vùng | DTW gần nhất trong 30 từ | 2 từ gần tiếp theo | tỉ lệ frame có hình tay ILY |
|---|---|---|---|---|---|---|
| W03373N | thương yêu | động từ | Nam (có B/T) | ông bà 1.24 | đi học 1.26, mười 1.32 | 0% |
| W03450N | thương yêu ("như yêu thương") | danh từ | Nam (có B/T) | ông bà 1.32 | đi học 1.56, đi 1.76 | 5% |
| W04056N | tôi yêu bạn | động từ | Nam (có B/T) | **sáu 1.15** | mười 1.25, không 1.25 | 2% |
| W04058N | yêu mến (yêu quí) | tính từ | Nam (có B/T) | hai 2.44 | sáu 2.44, bảy 2.46 | 0% |
| W03451 | tình yêu | danh từ | không ghi (một video) | chị 1.57 | tạm biệt 2.05, chúng tôi 2.22 | 0–8% |

Các mục khác có chữ "yêu"/"thương" nhưng nghĩa khác hoặc là câu: người yêu (W02439), dễ thương (W01027),
yêu cầu (W04057), yêu nước Việt Nam (D0232), bạn yêu tôi / tôi yêu bạn ấy / … (D0138–D0142, chỉ một video).

- Cả 5 mục đều ≥ 1.0 so với 30 từ. "tôi yêu bạn" gần số đếm nhất (sáu 1.15).
- Không mục nào dùng hình tay ILY (tỉ lệ frame có hình tay ILY ≤ 8%, đo bằng một phép thử thô: đầu ngón xa
  cổ tay hơn khớp giữa ngón). Vì vậy video QIPEDC **không thay được** video ILY.
- Keypoint các mục này nằm ở `data/raw/candidates_yeu/` (không đưa lên git). Chạy lại:
  `python -m data_collection.compare_signs --extra data/raw/candidates_yeu/qipedc`.

## 3. Định dạng lưu trữ RAW `voya1605` (trùng VOYA_VSL)

Mỗi frame là 1605 số float32, toạ độ ảnh thô của MediaPipe (x, y ∈ [0, 1]); phần không
phát hiện được điền 0. Đã kiểm chứng trên `class_0001.npz` (vai = pose 11/12 ở cột 33–38).

| Cột | Nội dung | Số giá trị |
|---|---|---|
| 0–74 | Pose 25 điểm thân trên (MediaPipe 0..24) × (x, y, z) | 75 |
| 75–1478 | Face mesh 468 điểm × (x, y, z) | 1404 |
| 1479–1541 | Tay trái (của người ký) 21 điểm × (x, y, z) | 63 |
| 1542–1604 | Tay phải 21 điểm × (x, y, z) | 63 |

Lý do lưu dạng thô, tương thích VOYA:
- Dùng chung **một** hàm chuẩn hóa cho VOYA, video QIPEDC, dữ liệu tự quay và luồng live.
- Đổi cách chuẩn hóa hoặc tập điểm mặt sau này không cần quay lại.

## 4. Định dạng đặc trưng `FEATURE` 294 chiều (KeypointFrame / mô hình)

`backend/keypoints/normalize.py`:
1. Sửa tỷ lệ khung hình: x, z × (W/H).
2. Gốc = trung điểm 2 vai, đơn vị = độ rộng vai. Khi vai suy biến (quay nghiêng):
   đơn vị = 2 × khoảng cách mũi → trung điểm vai. Vẫn suy biến thì loại frame (`invalid_scale`).
3. Pose 25 điểm (75), mặt rút gọn 31 điểm (93: lông mày, mắt, môi, mũi, viền mặt),
   2 tay (63 + 63). Tay hoặc mặt thiếu thì điền 0 trong vector, là `None` trong KeypointFrame.
4. Mọi giá trị phải hữu hạn và |v| ≤ 10 độ rộng vai.

## 5. Độ dài cửa sổ: 80 frame (2.67 s @ 30 FPS)

Đo trên 30 video tham chiếu (`python -m data_collection.sign_durations`, bảng từng từ ở
[sign_durations.md](sign_durations.md), cột "đoạn ký" ở bảng mục 2).
- **Đoạn ký** = giao của (a) đoạn thấy tay và (b) đoạn cổ tay chuyển động nhanh hơn 0.5 độ rộng vai/giây
  (`backend/keypoints/window.signing_segment`).
  (a) bỏ đoạn tay còn ngoài khung. (b) bỏ đoạn đặt tay yên chờ: 6/30 video thấy tay suốt cả video,
  nên chỉ đo "thấy tay" sẽ cho kết quả quá dài, đến 4.27 s.
- Đo theo **timestamp** chứ không đếm frame, vì video "bố" quay ở 23.976 FPS, các video khác ở 29.97 FPS.

Phân bố thời lượng đoạn ký (30 từ, nguồn qipedc):

| phân vị | giây | frame @30 FPS |
|---|---|---|
| p50 | 1.75 | 53 |
| p75 | 1.98 | 59 |
| p90 | 2.20 | 66 |
| p95 | 2.63 | 79 |
| max | 2.97 | 89 |

| cửa sổ (frame) | giây | % số từ nằm gọn |
|---|---|---|
| 30 | 1.00 | 0% |
| 45 | 1.50 | 13% |
| 60 | 2.00 | 73% |
| 75 | 2.50 | 93% |
| 80 ← đang dùng | 2.67 | 93% |
| 90 | 3.00 | 100% |

Gợi ý: cửa sổ ≥ 80 frame để phủ 95% số từ (làm tròn lên bội số 5).

**Quyết định: `WINDOW_FRAMES = 80`** (`backend/keypoints/window.py`), bằng phân vị 95 (79 frame) làm tròn lên.
- Với 30 từ, 80 frame chứa trọn 28/30 từ (93%). Hai từ vượt là **tháng 2.77 s** và **xin lỗi 2.97 s**,
  dài hơn cửa sổ 0.1–0.3 s.
- 60 frame (dự kiến ban đầu) chỉ chứa 73%. 90 frame chứa 100% nhưng làm trễ nhận dạng thêm 0.33 s.
- Người ký mẫu QIPEDC ký chậm và rõ cho mục đích dạy. Sau buổi quay đầu tiên, chạy
  `python -m data_collection.sign_durations --source self` để đo lại; nếu tốc độ tự nhiên nhanh hơn
  thì giảm cửa sổ (chỉ cần sửa một hằng số).

Hệ quả:
- **Quay theo thời lượng**: mỗi mẫu quay đủ 2.67 s (`record.py --seconds`, mặc định = cửa sổ),
  không đếm frame. Mẫu lưu ở FPS gốc kèm timestamp; `SampleMeta` v2 ghi `target_duration_ms` và
  kiểm tra timestamp tăng dần, mẫu đủ thời lượng.
- **Nội suy về 80 frame theo thời gian** (`window.resample_sequence`). Mẫu ngắn hoặc FPS thấp được
  kéo giãn, mẫu dài được nén. Khối bị thiếu (tay ngoài khung) **không bị nội suy với 0**: lấy trạng thái
  có/không của frame gần nhất.
- Ngưỡng chất lượng "frame thấy tay" hạ từ 60% xuống **40%**, vì cửa sổ dài hơn có cả tư thế nghỉ.

## 6. Lưu ý cho GĐ2
- Video QIPEDC có đoạn nghỉ ở đầu và cuối: lấy cửa sổ 80 frame quanh `signing_segment` khi dùng làm tập test.
- VOYA không ghi tỷ lệ khung hình, nên khi chuẩn hóa cần giả định aspect (sẽ ước lượng ở GĐ2).
- **Đánh giá theo nhóm:** ngoài accuracy/F1 chung, báo cáo riêng accuracy và macro-F1 cho
  **nhóm số đếm** (id 19–29, `category = "số đếm"`) và **nhóm từ thường** (id 0–18), kèm ma trận nhầm lẫn
  từng nhóm. Theo dõi riêng các cặp từ thường có DTW thấp nhất: bố ↔ hiểu 0.78, chào ↔ không 1.05,
  em trai ↔ hiểu 1.08, đi học ↔ chào 1.16, ông bà ↔ em trai 1.16.
