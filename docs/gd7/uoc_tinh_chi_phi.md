# Ước tính token và chi phí GĐ7

Sinh bởi `python -m experiments.estimate --write` (2026-12-12). Chưa gọi LLM lần nào.

- Model `gpt-6.1-sol`, giá 2 USD đầu vào và 10 USD đầu ra mỗi 1 triệu token (bảng giá trong `monitoring.toml`: giá niêm yết của OpenAI; endpoint trung gian có thể tính khác).
- Đã đo bằng bộ mã hóa `o200k_base`: đầu vào khoảng 321 token mỗi lần gọi, câu trả lời khoảng 50 token.
- **Giả định, chưa đo:** token suy luận ẩn 100 (cột thấp) hoặc 300 (cột dự kiến) mỗi lần gọi; 10% lần đầu sai.
- Cột xấu nhất: số lần gọi tối đa, và mọi câu trả lời đều dùng hết `LLM_MAX_TOKENS` = 2000. Gần như không thể xảy ra.

| thí nghiệm | thấp: lần gọi | token vào / ra | USD | dự kiến: lần gọi | token vào / ra | USD | xấu nhất: lần gọi | token vào / ra | USD | ngân sách đề nghị |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 934 | 310k / 140k | 2.02 | 934 | 310k / 327k | 3.89 | 2376 | 1024k / 4752k | 49.57 | 6 USD |
| B | 806 | 268k / 121k | 1.74 | 806 | 268k / 282k | 3.36 | 2944 | 1269k / 5888k | 61.42 | 6 USD |
| C | 6329 | 2101k / 949k | 13.70 | 6329 | 2101k / 2215k | 26.35 | 18335 | 7902k / 36670k | 382.50 | 40 USD |
| **cộng** |  |  | **17.46** |  |  | **33.60** |  |  | **493.49** | **52 USD** |

Ngân sách đề nghị = 1,5 lần cột dự kiến, truyền bằng `--budget-usd`. Script dừng **trước** lần gọi có thể làm vượt ngân sách; chạy lại cùng lệnh với số lớn hơn thì chạy tiếp từ chỗ dừng.

Thời gian của C: dự kiến khoảng 101 phút, tối đa 298 phút.
