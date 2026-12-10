# data_collection — GĐ1: thu dữ liệu và trích keypoint

Mọi lệnh chạy từ **thư mục gốc dự án**, với môi trường ảo đã kích hoạt
(`.venv\Scripts\activate` trên Windows).

## Quy trình một buổi quay

```powershell
# 0. (một lần) tải 30 video tham chiếu QIPEDC (miền Nam) và trích keypoint từ chúng
python -m data_collection.download_references
python -m data_collection.extract_videos

# 1. người tham gia ký phiếu giấy docs/consent_form_vi.md, rồi đăng ký mã giả danh
python -m data_collection.consent add --signer S01 --handedness right

# 2. quay: lần lượt cả 30 từ, 40 mẫu/từ (chạy lại với --missing để quay tiếp phần còn thiếu)
python -m data_collection.record --signer S01 --all --samples 40
python -m data_collection.record --signer S01 --gloss "vui mừng" --samples 40

# 3. kiểm tra
python -m data_collection.stats --target 40
python -m data_collection.preview data\raw\self\vui_mung\S01_<...>.npy
```

### Phím tắt trong cửa sổ quay
| Phím | Tác dụng |
|---|---|
| SPACE | bắt đầu (đếm ngược 3 s), sau đó quay liên tục: mỗi mẫu 2.67 s (= cửa sổ 80 frame @30 FPS) → nghỉ 1.5 s → mẫu tiếp theo. Bấm lần nữa để tạm dừng |
| V | xem video tham chiếu QIPEDC của từ hiện tại |
| R | xoá mẫu vừa lưu (khi ký sai) |
| N / P | sang từ kế tiếp / từ trước |
| Q / ESC | thoát |

Mẫu tự bị **loại và yêu cầu quay lại** nếu < 90% frame hợp lệ, < 40% frame thấy tay,
hoặc FPS < 10 (`recorder.QualityConfig`).

### Mẹo để có dữ liệu tốt
- Ngồi cách camera ~1 m, thấy từ đầu đến thắt lưng, đủ sáng, phông nền đơn giản.
- Ký với **tốc độ tự nhiên**, gọn trong 2.67 s (thanh đỏ cuối màn hình cho biết thời gian còn lại).
- Mỗi mẫu bắt đầu **từ tư thế nghỉ** (tay để dưới) và kết thúc về tư thế nghỉ, đúng như khi dùng thật.
- Đa dạng hoá giữa các lượt: đổi nhẹ vị trí ngồi, khoảng cách, ánh sáng, áo.
- Chỉ ký **biến thể miền Nam**, đúng như video tham chiếu (phím V). Nếu người ký quen một cách khác,
  ghi chú lại, không tự đổi động tác.

## Các file

| File | Vai trò |
|---|---|
| `extractor.py` | `HolisticExtractor`: MediaPipe Tasks HolisticLandmarker → `RawParts`. Tự tải model `models/mediapipe/holistic_landmarker.task` lần đầu |
| `recorder.py` | `SampleRecorder`: gom N frame, đưa từng frame qua `KeypointValidator`, kiểm tra chất lượng mẫu |
| `record.py` | Giao diện webcam (OpenCV): đếm ngược, quay, lưu, hoàn tác |
| `record_session.py` | Quay theo **phiên**, mỗi phiên một split (train/test): trộn thứ tự, xem video mẫu (ILY: mô tả hình tay), quay 2.67 s qua pipeline live JPEG 90, xem lại rồi giữ (ENTER/K) hoặc quay lại (R), lưu ngay sau mỗi mẫu (`--resume`), cảnh báo MediaPipe p50 > 60 ms, `--check` kiểm tra test tách khỏi train |
| `multi_vsl.py` | Bộ Multi-VSL (không nằm trong repo): CSV chia của tác giả, bảng nhãn -> gloss (`LabelMap`), lọc nhãn trùng 31 từ, trích keypoint như live, DTW đối chiếu vùng miền với QIPEDC |
| `extract_videos.py` | Trích keypoint từ video (QIPEDC hoặc video bất kỳ) sang cùng định dạng |
| `download_references.py` | Tải 30 video tham chiếu từ QIPEDC (dự phòng: bản sao SignConnect), đối chiếu tên mục với danh mục QIPEDC |
| `sign_durations.py` | Đo thời lượng ký từng từ (tham chiếu hoặc tự quay), phân bố, độ phủ của các cỡ cửa sổ |
| `compare_signs.py` | DTW giữa các động tác tham chiếu: tìm cặp từ dễ nhầm (đã dùng để chọn từ điển) |
| `consent.py` | Sổ đăng ký người tham gia (mã giả danh), rút đồng ý thì xoá dữ liệu |
| `sample_io.py` | Định dạng lưu `.npy` + `.json` (`SampleMeta`) |
| `stats.py`, `preview.py`, `draw.py` | Thống kê/kiểm tra toàn vẹn, xem lại khung xương, vẽ |

Phần dùng chung với backend nằm trong `backend/`:
`schemas/keypoint.py` (**KeypointFrame**), `keypoints/layout.py`, `keypoints/normalize.py`,
`keypoints/validator.py`, `validation_log.py`, `vocab.py` + `resources/vocab.json`.

## Định dạng dữ liệu

```
data/raw/self/<slug>/S01_20261206-174719-531.npy    float32 (T, 1605), FPS gốc, T ≈ 2.67 s × FPS
data/raw/self/<slug>/S01_20261206-174719-531.json   SampleMeta: gloss, signer, fps, timestamps, aspect,
                                                     frame hợp lệ, số tay mỗi frame…
data/raw/qipedc/<slug>/W00489.npy                    (T, 1605), cả video tham chiếu
data/raw/self_test/<slug>/S01_….npy                  mẫu TEST tự quay (split="test"), không bao giờ vào train
data/raw/multi_vsl/<slug>/<tên video>.npy            trích từ Multi-VSL (không phân phối lại)
data/raw/sessions/<mã phiên>.json                    tiến độ phiên quay (record_session)
logs/validation_errors.jsonl                         frame bị loại + lý do (JSON lines)
```
Chi tiết bố cục 1605 → 294 chiều: [docs/data_sources.md](../docs/data_sources.md).

## Kiểm thử không cần webcam

```powershell
python -m pytest                                   # 52 test: schema, chuẩn hóa, cửa sổ, log, recorder, từ điển
python -m data_collection.record --signer S01 --gloss chào --samples 3 `
    --source data\external\qipedc\videos\W00489.mp4 --headless --out $env:TEMP\rec_test
```

Đặt `VSL_VERBOSE_MEDIAPIPE=1` để xem log C++ của MediaPipe khi cần gỡ lỗi.
