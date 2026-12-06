"""Công cụ 2: nhận dạng gloss từ chuỗi keypoint (cửa sổ 80 frame).

features   cửa sổ thời gian -> ma trận đặc trưng (80, 294), dùng chung cho train và live
models     LSTM, Transformer nhỏ (PyTorch, CPU)
bundle     lưu/nạp mô hình + cấu hình (đơn vị triển khai cho canary ở GĐ6)
validator  cổng xác thực GlossPrediction: gloss lỗi bị bỏ + ghi log
online     cửa sổ trượt: stride, ngưỡng tin cậy, ổn định qua N cửa sổ
"""
