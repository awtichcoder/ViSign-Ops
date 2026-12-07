Chế độ: **bootstrap**. Train 30 clip, val 30 clip, 30 epoch × 48 cửa sổ/gloss.

| kiến trúc | tham số | suy luận (ms/cửa sổ) | train (s) | val acc | val macro-F1 | acc số đếm | acc từ thường | blank đúng |
|---|---|---|---|---|---|---|---|---|
| lstm | 714,731 | 8.04 | 651 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| transformer | 472,939 | 4.77 | 966 | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |

### lstm (`lstm-voc3-bootstrap-20261207-1328`)

Kiểm định:

| nhóm | số cửa sổ | accuracy | macro-F1 |
|---|---|---|---|
| chung | 1200 | 100.0% | 100.0% |
| số đếm | 440 | 100.0% | 100.0% |
| từ thường | 760 | 100.0% | 100.0% |

Cặp cần theo dõi (tỷ lệ cửa sổ của từ trái bị đoán thành từ phải):

- bố → hiểu: 0.0% (n=40)
- hiểu → bố: 0.0% (n=40)
- em trai → hiểu: 0.0% (n=40)
- hiểu → em trai: 0.0% (n=40)

Nhầm nhiều nhất: 

### transformer (`transformer-voc3-bootstrap-20261207-1328`)

Kiểm định:

| nhóm | số cửa sổ | accuracy | macro-F1 |
|---|---|---|---|
| chung | 1200 | 100.0% | 100.0% |
| số đếm | 440 | 100.0% | 100.0% |
| từ thường | 760 | 100.0% | 100.0% |

Cặp cần theo dõi (tỷ lệ cửa sổ của từ trái bị đoán thành từ phải):

- bố → hiểu: 0.0% (n=40)
- hiểu → bố: 0.0% (n=40)
- em trai → hiểu: 0.0% (n=40)
- hiểu → em trai: 0.0% (n=40)

Nhầm nhiều nhất: 
