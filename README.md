# Dịch ngôn ngữ ký hiệu tiếng Việt thời gian thực

Hệ thống nhận ký hiệu qua webcam, ghép câu tiếng Việt bằng LLM với **đầu ra có cấu trúc**
(Pydantic, retry, fallback), có **giám sát** (OpenTelemetry + Phoenix) và **triển khai canary**.

```
webcam ─► MediaPipe Holistic ─► KeypointFrame ✔ ─► LSTM/Transformer ─► GlossPrediction ✔
                                (công cụ 1)                (công cụ 2)
      ─► gom câu ─► LLM ─► SignTranslation ✔ (retry/fallback/cache) ─► hiển thị + giọng nói
✔ = xác thực bằng schema Pydantic, lỗi ghi vào logs/validation_errors.jsonl
```

## Tiến độ

| Giai đoạn | Nội dung | Trạng thái |
|---|---|---|
| GĐ1 | Script thu dữ liệu, trích keypoint, schema `KeypointFrame` | ✅ xong |
| GĐ2 | Huấn luyện và đánh giá mô hình nhận dạng, schema `GlossPrediction` | ⏳ |
| GĐ3 | `.env`, `LLMClient`, `MOCK_LLM`, ghép câu có retry, fallback, cache, log | ⏳ |
| GĐ4 | Backend FastAPI + WebSocket, frontend React | ⏳ |
| GĐ5 | Tracing, dashboard, cảnh báo | ⏳ |
| GĐ6 | Router canary, rollback | ⏳ |
| GĐ7 | Thí nghiệm A, B, C | ⏳ |

## Cài đặt

Yêu cầu: Python 3.11+ (đã kiểm thử 3.12, Windows 11), webcam.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r data_collection\requirements.txt
python -m pytest
```

## Cấu trúc

```
backend/           schema Pydantic, chuẩn hóa + xác thực keypoint, log lỗi, từ điển gloss
  schemas/keypoint.py      KeypointFrame
  keypoints/               layout (bố cục), normalize (chuẩn hóa), validator (cổng xác thực),
                           window (cửa sổ 80 frame, đoạn ký, nội suy theo thời gian)
  validation_log.py        log lỗi xác thực JSON lines (dùng chung mọi bước)
  resources/vocab.json     30 gloss (miền Nam) + mã video QIPEDC
data_collection/   quay webcam, trích keypoint từ video, sổ đồng ý → xem data_collection/README.md
training/          (GĐ2)
frontend/  observability/  deployment/  experiments/   (GĐ4–7)
docs/              nguồn dữ liệu, phiếu đồng ý, kết quả thí nghiệm
data/  models/  logs/      sinh ra khi chạy, không commit
```

## Quyền riêng tư
- Chỉ lưu keypoint, không lưu video người tham gia; dữ liệu gắn mã giả danh.
- Chỉ chuỗi gloss dạng văn bản được gửi tới LLM. Không gửi video hay keypoint ra ngoài.
- `.env` (khóa API) nằm trong `.gitignore` và không bao giờ được in ra log hay trace.

## Nguồn dữ liệu
Video tham chiếu QIPEDC (Bộ GD&ĐT, biến thể miền Nam; bản sao SignConnect, MIT), VOYA_VSL (MIT) và dữ liệu tự quay. Xem [docs/data_sources.md](docs/data_sources.md).
