# nhat-ki.md: nhật ký kỹ thuật

Ghi lại lịch sử làm việc để sau này biết vì sao có thay đổi nào đó.

Quy tắc:
- Mỗi session thêm **một mục mới ở cuối file**. Chỉ thêm, không sửa hoặc xóa các mục cũ.
- Ghi quyết định và lý do, không chỉ ghi việc đã làm.

Mẫu:

```
## [Ngày giờ] - [Tên người làm] - [Nhánh]
- Việc đã làm:
- Quyết định kỹ thuật và lý do:
- Vấn đề gặp phải và cách xử lý:
- Commit liên quan:
```

---

## 2026-12-16 18:50 (UTC+7) - Claude (cho kiệt) - kiet
- Việc đã làm:
  - Tạo nhánh `kiet` từ `main` (commit `587c80b`), vì remote chỉ có `main`, chưa có nhánh riêng của ai.
  - Thêm `handoff.md` (trạng thái hiện tại, danh sách file, bước tiếp theo) và `nhat-ki.md` (file này).
  - Thêm vào `README.md` một mục ngắn trỏ tới hai file.
- Quyết định kỹ thuật và lý do:
  - Đặt hai file ở thư mục gốc repo để người hoặc AI mở repo thấy ngay, và để lượt chạy tự động đọc được mà không phải tìm.
  - "Bước tiếp theo" chỉ gồm việc làm được khi **không có** LLM thật, webcam hay dữ liệu mới (pytest, `--check`, `--plan`,
    chạy mock), vì phiên tự động không có `.env` và không có camera. Các việc cần người dùng được tách riêng thành danh sách
    "Đang chờ người dùng" để phiên sau không cố làm.
  - Không đổi code trong session này.
- Vấn đề gặp phải và cách xử lý:
  - Chưa chạy `python -m pytest` trong session này (môi trường chưa cài thư viện của dự án); đưa thành bước 1 của phiên sau.
- Commit liên quan: `741670d` (thêm handoff.md, nhat-ki.md, mục README), đã push lên `origin/kiet`, không conflict với `main`.

## 2026-12-17 05:00 (UTC+7) - Claude (cho kiệt) - main
- Việc đã làm:
  - Chạy lại lượt đêm 17/12 (lượt tự động trước đó không push được). Lấy `main` mới nhất (`26dbad9`, trùng `origin/kiet`).
  - Chạy `python -m pytest` trên máy cloud (Python 3.13), chưa cài thư viện của dự án: 72 pass, 1 fail, 9 file test
    không nạp được.
  - Thử `experiments.gloss_sequences --check` và ba lệnh `--plan` của GĐ7: đều dừng ở `import pydantic_settings`.
  - Cập nhật `handoff.md` (trạng thái, kết quả test, bước tiếp theo) và chuyển quy trình sang làm trên `main`.
- Quyết định kỹ thuật và lý do:
  - Không cài thư viện trong `requirements.txt` ở phiên này: việc cài cần kiệt đồng ý trước. Đã hỏi kiệt; bước 1 của
    `handoff.md` giờ là cài rồi chạy lại.
  - Không sửa code và không sửa test: cả 10 chỗ hỏng đều là `ModuleNotFoundError` (`pydantic_settings`, `fastapi`, `cv2`,
    `torch`), không phải lỗi logic.
  - Làm thẳng trên `main` theo lời kiệt ngày 16/12/2026 ("main lun"); dòng "Không push thẳng lên `main`" trong quy trình
    của `handoff.md` được đổi cho khớp.
- Vấn đề gặp phải và cách xử lý:
  - Môi trường thiếu thư viện nên chưa kiểm được GĐ7 bằng mock. Ghi danh sách test hỏng theo từng thư viện vào
    `handoff.md` để phiên sau biết cài xong thì chạy lại những file nào.
- Commit liên quan: không có commit code. Mục này và `handoff.md` nằm trong commit ngay sau `26dbad9` trên `main`.

## 2026-12-17 05:20 (UTC+7) - Claude (cho kiệt) - main
- Việc đã làm:
  - Được kiệt đồng ý, cài thư viện trong `backend/`, `data_collection/`, `training/requirements.txt` vào một venv trên máy
    cloud (torch lấy từ PyPI vì máy cloud không vào được kho bản CPU của PyTorch). Cài thêm `ruff` để chạy cấu hình lint
    có sẵn trong `pyproject.toml`.
  - `python -m pytest`: 289 test pass (288 test cũ và 1 test mới).
  - `experiments.gloss_sequences --check` in `khớp`. Ba lệnh `--plan` khớp bảng `docs/gd7/README.md` §6 (C phải tính với
    cấu hình LLM thật vì ở chế độ mock nó dùng canary 10%).
  - Chạy mock: thí nghiệm A chạy hết; thí nghiệm B chạy hết phần gloss, phần keypoint dừng vì thiếu gói mô hình.
  - Sửa `experiments/exp_b_tool_validation.py` để kiểm tra gói trước khi gọi LLM, thêm test.
- Quyết định kỹ thuật và lý do:
  - Lỗi thiếu gói ở B trước đây nổ ra **sau** khi phần gloss đã gọi LLM xong, nên khi chạy thật sẽ mất tiền mà không có file
    `.json`/`.md` kết quả. Đưa phần kiểm tra lên trước là sửa nhỏ nhất; không tự tìm gói khác vì gói stable là cái
    `releases.toml` chọn.
  - Không chạy phần keypoint của B và thí nghiệm C trên cloud: cần `models/` và video QIPEDC, đều không commit (đúng như
    `.gitignore`), và C còn đo độ trễ nên phải chạy trên máy thật.
  - Không sửa cảnh báo ruff trong phiên này để giữ commit gọn; đưa thành bước tiếp theo.
- Vấn đề gặp phải và cách xử lý:
  - `download.pytorch.org` bị chặn từ máy cloud; dùng torch trên PyPI (2.15.0), test vẫn pass.
  - `ruff` phát hiện `tools/live_configs.py` dòng 206 chỉ parse được từ Python 3.12 trong khi dự án ghi hỗ trợ 3.11; ghi vào
    bước tiếp theo.
- Commit liên quan: `b1c0bc5` (sửa thí nghiệm B và test), đã push lên `main`, không conflict. Mục này và `handoff.md` nằm
  trong commit ngay sau.

## 2026-12-17 06:30 (UTC+7) - Claude (cho kiệt) - main
- Việc đã làm:
  - Theo lời kiệt ("dồn hết toàn lực trong hôm nay xong project"), làm hết các việc chạy được trên máy cloud.
  - Sửa `tools/live_configs.py` để parse được trên Python 3.11; tạo thêm venv Python 3.11 và chạy toàn bộ test trên cả 3.11 và 3.13.
  - `ruff check --fix` loại an toàn trên toàn repo.
  - Thêm `python -m tools.gd7_preflight`: liệt kê điều còn thiếu trước khi chạy GĐ7 (thư viện, `.env`, `MOCK_LLM`, bộ chuỗi gloss,
    gói stable, keypoint và video QIPEDC) kèm lệnh sửa; 6 test.
  - Thử trọn GĐ7 bằng mock: tải 30 video QIPEDC (bản sao SignConnect trên Hugging Face, vì máy cloud không vào được
    qipedc.moet.gov.vn), trích keypoint, train một gói LSTM bootstrap tạm, rồi chạy A, B (cả phần keypoint), C (5 kịch bản) và
    `experiments.report`. Dữ liệu, gói và kết quả mock ở ngoài repo hoặc bị `.gitignore` chặn, không commit.
  - Sửa thí nghiệm C (xem dưới), thêm 2 test. Tổng 297 test pass.
- Quyết định kỹ thuật và lý do:
  - Ruff: dùng `--unfixable RUF100`. Ruff 0.17 bật nhiều luật hơn bản cũ nên coi nhiều `# noqa` là thừa; xóa chúng sẽ mất các
    ghi chú lý do bảo mật (ví dụ `S310 (chỉ loopback)`, `S301`) và làm cảnh báo hiện lại khi dùng ruff khác phiên bản.
    Không sửa 60 cảnh báo `ISC004` và các loại cần `--unsafe-fixes`: đổi hành vi hoặc chỉ là kiểu viết.
  - `gd7_preflight` không gọi `llm_ping` (tốn một lần gọi) và chỉ in tên biến `.env` còn thiếu, không in giá trị; có test kiểm tra.
  - Thí nghiệm C lấy gói stable qua `bundle_path` (tôn trọng `LIVE_BUNDLE`) cho giống máy chủ live và thí nghiệm B. Trước đây
    nó đọc thẳng `releases.toml`, nên đặt `LIVE_BUNDLE` thì máy chủ dùng một gói, gói yếu lại dựng từ gói khác.
  - C kiểm tra gói và 30 video **trước** khi chạy MediaPipe trên 30 video và train gói yếu (vài phút), giống cách B đã làm;
    `train_weak_bundle` đọc `bundle.json` của stable trước khi train.
  - Không viết script `.ps1` chạy cả GĐ7: không có PowerShell trên cloud để thử. Ghi lệnh từng bước vào `handoff.md`.
- Vấn đề gặp phải và cách xử lý:
  - MediaPipe trên cloud thiếu `libEGL.so.1`: cài `libegl1`, `libgles2` vào máy cloud (không ảnh hưởng repo).
  - C dừng ở cổng A/A vì canary trong `releases.toml` trỏ tới gói `lstm-voc3-bootstrap-20261207-1328` (chỉ có trên máy kiệt).
    Đây là cấu hình đúng; trên cloud chép gói tạm vào đúng tên thư mục đó để thử, không đổi `releases.toml`.
  - `train` ghi đè `docs/gd2/train_summary.md` và ma trận nhầm lẫn: đã khôi phục, không commit số của gói tạm.
- Commit liên quan: `5623571` (Python 3.11, ruff), `2f21ed1` (`gd7_preflight`), `1703bdf` (thí nghiệm C), đã push lên `main`,
  không conflict. Mục này và `handoff.md` nằm trong commit ngay sau.

## 2026-12-17 07:00 (UTC+7) - Claude (cho kiệt) - main
- Việc đã làm:
  - Trên máy kiệt: định làm GĐ7 thật theo `handoff.md`, nhưng `git pull` vướng 30 file sửa và 8 file mới chưa commit từ ngày
    12/12 (thiết kế lại GĐ7: cổng không thua kém, bộ chuỗi v2, `--budget-usd`, `--pilot`, kế hoạch phân tích chốt trước).
    Thử ghép trong worktree tạm: xung đột 8 file. Dừng và hỏi kiệt; kiệt chọn ghép bản 12/12 vào `main`.
  - Cất phần việc vào stash (giữ làm bản sao lưu), `pull --ff-only`, `stash apply`, gỡ 8 chỗ xung đột, sửa 1 test hỏng,
    thêm 2 kiểm tra vào `gd7_preflight`. 319 test pass; preflight chỉ còn `MOCK_LLM`.
  - Commit `b351fbd`, push lên `main` sau khi quét khóa và file dữ liệu trên toàn lịch sử (không thấy gì).
- Quyết định kỹ thuật và lý do:
  - Không tự chọn một bên khi gặp xung đột: kế hoạch 12/12 chỉ cho báo cáo lần chạy LLM thật đầu tiên, chạy nhầm thiết kế là
    mất lần đó và tốn tiền.
  - Lấy bản 12/12 cho phần logic thí nghiệm (`RunFiles`, ngân sách, seed), nhưng giữ hai bước kiểm tra của `main` (gói của B,
    gói và video của C) và đặt chúng trước mọi lần gọi LLM, để thiếu gói thì dừng trước khi tốn tiền.
  - `gd7_preflight` kiểm thêm giá model vì bản 12/12 bắt `--budget-usd` khi chạy thật và dừng nếu không biết giá; kiểm thêm
    bộ chuỗi v2 vì cổng của C dùng nó.
  - Chạy thử dùng `--pilot` thay cho `--limit 5` trong `handoff.md` cũ: `--limit` lấy câu trong bộ đánh giá.
  - Ghi vào mục 7 của `ke_hoach_phan_tich.md` rằng file commit ngày 17/12 chứ không phải 12/12, và chưa có lần gọi LLM thật nào
    (đã kiểm `logs/`), để mốc thời gian của kế hoạch vẫn trung thực.
  - Dừng trước `backend.llm_ping`: từ bước này là gọi LLM thật, tốn tiền; chờ kiệt đồng ý.
- Vấn đề gặp phải và cách xử lý:
  - Test `test_exp_c_min_sentences_match_the_release_config` hỏng ngay trong bản 12/12 (`min_sentences` đã đổi thành
    `min_llm_sentences`, `min_sentences_latency`): sửa test theo `for_backend()`.
  - Máy kiệt chưa cài `ruff` trong `.venv`, nên chưa chạy lint sau khi ghép.
- Commit liên quan: `b351fbd` (ghép GĐ7), đã push lên `main`, không conflict. Mục này và `handoff.md` nằm trong commit ngay sau.

## 2026-12-18 00:55 (UTC+7) - Claude (lượt đêm tự động, cho kiệt) - main
- Việc đã làm:
  - Đọc `handoff.md`: các bước 1–6 đều cần kiệt (khóa LLM thật, tốn tiền; webcam; quay mẫu; dữ liệu Multi-VSL). Không gọi LLM.
  - Chọn một việc làm được trên máy cloud: lint phần ghép GĐ7 ngày 17/12 (máy kiệt chưa cài `ruff` nên chưa lint sau khi ghép)
    và chạy lại test trên Python 3.11 (bản dự án ghi hỗ trợ) và 3.12 (bản trên máy kiệt).
  - `ruff check --fix --unfixable RUF100`: 14 chỗ an toàn (sắp import, bỏ import `Path` thừa, bỏ ngoặc kép kiểu).
  - Sửa 4 lỗi `F821` (tên không xác định) ở `backend/keypoints/validator.py`.
  - Thêm `CHAY.md` (commit `8872812` của kiệt) vào bảng file trong `handoff.md`.
- Quyết định kỹ thuật và lý do:
  - `F821` không gây lỗi lúc chạy hiện nay: lambda được gọi ngay trong khối `except ... as e`. Nhưng Python xóa `e` khi ra khỏi
    khối, nên nếu sau này `_reject` lưu lambda để gọi muộn thì sẽ hỏng; giữ lỗi qua tham số mặc định `err=e` vừa an toàn vừa
    làm `ruff` sạch lỗi loại `F`. Test `test_validator_rejects_and_logs` đi qua cả hai nhánh (`no_pose`, `value_error`).
  - Giữ nguyên quyết định ngày 17/12: không sửa `ISC004` và các loại cần `--unsafe-fixes` (135 cảnh báo kiểu viết).
  - Ghi rõ trong `handoff.md` là không còn việc nào làm được trên máy cloud mà không cần kiệt, để các lượt đêm sau báo lại thay
    vì tạo việc không cần thiết.
- Vấn đề gặp phải và cách xử lý: không có. 319 test pass trên Python 3.11 và 3.12.
- Commit liên quan: `3399a8d` (lint), đã push lên `main`, không conflict. Mục này và `handoff.md` nằm trong commit ngay sau.

## 2026-12-18 13:30 (UTC+7) - Claude (cho kiệt) - claude/project-thread-5e25wy
- Việc đã làm:
  - Tạo nhánh `claude/project-thread-5e25wy` từ `main` (`b4728d5`) để làm phần phía ViSign của kế hoạch ghép với ObservantAI
    (repo của Khoa), theo lời kiệt "làm bên repo của tôi". Không đẩy lên `main`, không đụng nhánh `khoa`, `kiet`.
  - Thêm `GET /health` vào máy chủ live và thư mục `integrations/observant_ai/` (4 tool, file services mẫu, README).
  - 19 test mới; 338 test pass trên Python 3.12.
- Quyết định kỹ thuật và lý do:
  - Giữ đúng 4 tên tool và hình dạng output của ObservantAI thay vì thêm tool mới: model 4B chọn tool kém đi khi danh sách dài.
  - `get_metrics` đọc `/api/monitor` chứ không thêm `/metrics` Prometheus: ViSign là một tiến trình xử lý luồng, không có
    request HTTP để đếm; số liệu có nghĩa là độ trễ từng khâu, FPS, bỏ frame, ghép câu. Output rút từ khoảng 9 KB còn 1 KB vì
    context của model chỉ 4096 token.
  - `get_recent_logs` đọc `logs/alerts.jsonl` và đổi trạng thái cảnh báo sang mức log (critical đang bật = error, warning đang
    bật = warning, đã tắt = info) để tham số `level` của ObservantAI dùng được như cũ. Bỏ các nhãn phiên bản dài trong từng dòng.
  - `stage_origin_hint` do code rút ra (giống nguyên tắc của Khoa: code kết luận, LLM diễn đạt), phân biệt MediaPipe chậm,
    mạng hoặc trình duyệt, camera gửi nhanh quá, LLM sai, LLM chậm, mô hình kẹt, chi phí.
  - `/health` chỉ `degraded` khi có cảnh báo critical hoặc không nạp được mô hình/LLM; warning (vd `daily_tokens`) không tính
    là sự cố. `/health` không gọi LLM để không tốn tiền khi agent hỏi liên tục.
  - `visign_tools.py` không import gì từ `backend/` để Khoa chép sang repo ObservantAI được.
- Vấn đề gặp phải và cách xử lý:
  - Đẩy nhánh sang repo của Khoa bị từ chối (repo không thuộc quyền của phiên này); kiệt đã tự tạo nhánh `visign-adapter` bên đó.
    Phiên này chỉ đọc repo của Khoa.
  - Python 3.13 của máy cloud thiếu gói; dùng môi trường Python 3.12 riêng để chạy test.
- Commit liên quan: `ee22cf1` (code và test). Mục này và `handoff.md` nằm trong commit ngay sau, trên cùng nhánh.
