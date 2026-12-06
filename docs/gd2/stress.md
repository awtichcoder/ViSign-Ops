Tập: `lstm-voc3-bootstrap-20261206-1930`, `transformer-voc3-bootstrap-20261206-1930`. 40 cửa sổ/gloss mỗi mức.
Mức 1× = tăng cường lúc huấn luyện (xoay 12°, co giãn 12%, dịch 0.1 vai, cỡ tay 12%, nhiễu 0.01, mất tay ≤ 8 frame).

| kiến trúc | mức nhiễu | acc | macro-F1 | acc số đếm | acc từ thường | blank đúng | nhầm bố↔hiểu / em trai↔hiểu (TB 2 chiều) | nhầm nhiều nhất |
|---|---|---|---|---|---|---|---|---|
| lstm | 1× | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% / 0.0% | - |
| lstm | 1.5× | 99.9% | 99.9% | 99.8% | 100.0% | 100.0% | 0.0% / 0.0% | bảy→mười ×1 |
| lstm | 2× | 99.9% | 99.9% | 100.0% | 99.9% | 100.0% | 0.0% / 0.0% | làm việc→bạn ×1 |
| lstm | 2.5× | 99.5% | 99.5% | 99.8% | 99.3% | 100.0% | 0.0% / 0.0% | mười→chín ×1, làm việc→bạn ×1, giúp đỡ→bạn ×1 |
| transformer | 1× | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% / 0.0% | - |
| transformer | 1.5× | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% | 0.0% / 0.0% | - |
| transformer | 2× | 99.9% | 99.9% | 99.8% | 100.0% | 100.0% | 0.0% / 0.0% | ba→hai ×1 |
| transformer | 2.5× | 99.9% | 99.9% | 100.0% | 99.9% | 100.0% | 0.0% / 0.0% | làm việc→bạn ×1 |
