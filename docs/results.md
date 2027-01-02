# Kết quả chi tiết

Bảng Hits@1 chính nằm trong [README](../README.md#kết-quả). Mọi số là phần trăm trên tập test. Agent báo trung bình ± độ lệch chuẩn của 3 seed; LLM-only chạy một lần trên 500 câu mỗi tập (PQL đủ 264 câu).

## F1

| Phương pháp | PQ | PQL | MetaQA 1-hop | MetaQA 2-hop | MetaQA 3-hop |
|---|---|---|---|---|---|
| LLM-only | 16.57 | 10.42 | 11.34 | 9.13 | 13.92 |
| RL-only | 89.29 ± 2.99 | 86.21 ± 2.19 | 97.82 ± 0.22 | 92.18 ± 0.07 | 88.93 ± 0.27 |
| RL-only, khởi tạo ConvE | 90.32 ± 1.29 | 90.03 ± 0.62 | 96.82 ± 1.90 | 92.27 ± 0.76 | 90.29 ± 0.68 |
| **RL+PP, khởi tạo ConvE** | 91.43 ± 0.81 | 91.67 ± 1.09 | 95.94 ± 3.53 | 93.23 ± 0.41 | 92.32 ± 0.09 |
| Bỏ ConvE | 89.70 ± 1.56 | 91.79 ± 0.66 | 97.54 ± 0.46 | 93.27 ± 0.03 | 91.61 ± 0.29 |
| Thêm LEGAT | 91.51 ± 1.69 | 90.36 ± 0.74 | 93.88 ± 3.61 | 93.33 ± 0.28 | 92.17 ± 0.32 |

F1 1-hop của RL+PP dao động lớn vì seed 0 hay đi `written_by → written_by_inv → written_by`. Đường này trả thêm những người cùng viết phim khác, nên F1 giảm trong khi Hits@1 gần như không đổi.

## Hits@1 của PQ và PQL theo số hop

| Phương pháp | PQ 2-hop | PQ 3-hop | PQL 2-hop | PQL 3-hop |
|---|---|---|---|---|
| LLM-only | 18.52 | 16.44 | 11.88 | 9.62 |
| RL-only | 90.05 ± 4.99 | 90.45 ± 2.50 | 91.88 ± 1.08 | 83.97 ± 2.78 |
| RL-only, khởi tạo ConvE | 90.23 ± 1.60 | 92.18 ± 1.55 | 94.38 ± 0.62 | 87.82 ± 0.56 |
| **RL+PP, khởi tạo ConvE** | 88.66 ± 1.51 | 93.46 ± 0.33 | 94.17 ± 1.30 | 88.46 ± 0.96 |
| Bỏ ConvE | 91.10 ± 1.57 | 90.38 ± 1.39 | 94.79 ± 0.72 | 87.82 ± 0.56 |
| Thêm LEGAT | 89.01 ± 1.39 | 93.27 ± 1.50 | 92.29 ± 0.36 | 88.14 ± 2.42 |

## PQL khi bỏ câu test trùng với tập train

PQL gốc có 2.625 câu hỏi nhưng chỉ 2.114 câu khác nhau, nên sau khi chia 8:1:1 có 57/264 câu test trùng nguyên văn với câu train. Bảng dưới chấm lại các dự đoán đã có trên 207 câu còn lại; agent không được train lại. PQ không có câu test nào trùng với tập train.

| Phương pháp | Hits@1, đủ 264 câu | Hits@1, 207 câu không trùng | F1, 207 câu không trùng |
|---|---|---|---|
| RL-only | 88.76 ± 0.95 | 88.73 ± 0.74 | 86.86 ± 1.91 |
| RL-only, khởi tạo ConvE | 91.79 ± 0.44 | 90.66 ± 0.28 | 89.76 ± 0.65 |
| **RL+PP, khởi tạo ConvE** | 91.92 ± 1.09 | 90.98 ± 1.12 | 90.66 ± 1.12 |
| Bỏ ConvE | 92.05 ± 0.66 | 91.14 ± 0.56 | 90.82 ± 0.56 |
| Thêm LEGAT | 90.66 ± 0.79 | 89.86 ± 0.48 | 89.48 ± 0.41 |

Tính lại bằng `python scripts/score_without_duplicates.py --dataset pql-mix`, sau khi giải nén các file prediction của agent vào `outputs/`.

## PQ và PQL trên câu test có đường đi chưa gặp khi train

PQ và PQL được chia theo câu hỏi, nên 87% câu test PQ và 56% câu test PQL có cùng topic entity và chuỗi relation gốc với một câu train, thường chỉ khác cách diễn đạt. Bảng dưới chấm lại các dự đoán đã có trên những câu còn lại: 90 câu PQ và 115 câu PQL.

| Phương pháp | PQ, Hits@1 | PQ, F1 | PQL, Hits@1 | PQL, F1 |
|---|---|---|---|---|
| RL-only | 82.59 ± 1.70 | 82.59 ± 1.70 | 83.48 ± 0.87 | 81.91 ± 2.19 |
| RL-only, khởi tạo ConvE | 85.93 ± 1.70 | 85.68 ± 1.30 | 86.09 ± 0.87 | 85.35 ± 0.55 |
| **RL+PP, khởi tạo ConvE** | 85.56 ± 4.84 | 85.56 ± 4.84 | 86.96 ± 0.87 | 86.96 ± 0.87 |
| Bỏ ConvE | 80.37 ± 3.39 | 80.37 ± 3.39 | 87.25 ± 0.50 | 87.25 ± 0.50 |
| Thêm LEGAT | 86.30 ± 2.31 | 86.30 ± 2.31 | 85.80 ± 1.33 | 85.80 ± 1.33 |

Tính lại bằng cùng script, với `--dataset pq-mix` và `--dataset pql-mix` (cột `unseen path`).

## Tỷ lệ đi đúng chuỗi relation gốc

Phần trăm câu test mà đường đi của đáp án đứng đầu trùng với chuỗi relation gốc (bỏ qua `NO_OP`), trung bình 3 seed. MetaQA không có chuỗi relation gốc.

| Phương pháp | PQ | PQL |
|---|---|---|
| RL-only | 83.4 | 26.5 |
| RL-only, khởi tạo ConvE | 75.3 | 27.9 |
| **RL+PP, khởi tạo ConvE** | 87.6 | 39.1 |
| Bỏ ConvE | 85.3 | 40.4 |

## Câu hỏi tiếng Việt

500 câu MetaQA mỗi hop, dịch sang tiếng Việt. KG giữ tiếng Anh, agent chỉ train bằng câu hỏi tiếng Anh. Hits@1 tiếng Anh trên cùng các câu này nằm trong README.

**Hits@1**

| Phương pháp | 1-hop | 2-hop | 3-hop |
|---|---|---|---|
| LLM-only | 10.80 | 7.60 | 17.00 |
| RL-only | 89.40 ± 5.30 | 45.60 ± 1.39 | 38.87 ± 4.15 |
| RL-only, khởi tạo ConvE | 89.13 ± 1.94 | 59.53 ± 13.12 | 46.00 ± 4.36 |
| **RL+PP, khởi tạo ConvE** | 94.07 ± 0.42 | 64.60 ± 1.06 | 49.40 ± 7.69 |
| Bỏ ConvE | 87.73 ± 6.33 | 57.13 ± 3.06 | 40.87 ± 4.11 |

**F1**

| Phương pháp | 1-hop | 2-hop | 3-hop |
|---|---|---|---|
| LLM-only | 8.05 | 6.05 | 9.36 |
| RL-only | 90.05 ± 6.33 | 49.30 ± 1.07 | 26.11 ± 2.46 |
| RL-only, khởi tạo ConvE | 89.36 ± 2.59 | 60.40 ± 12.29 | 39.61 ± 5.84 |
| **RL+PP, khởi tạo ConvE** | 94.37 ± 0.90 | 64.96 ± 1.11 | 44.28 ± 10.47 |
| Bỏ ConvE | 87.96 ± 6.90 | 61.23 ± 2.98 | 35.04 ± 4.61 |

## Planner trên câu hỏi tiếng Anh và tiếng Việt

Cùng 500 câu test mỗi hop, tính bằng `scripts/planner_stats.py`.

| Tập | Kế hoạch hợp lệ | Ra đúng tập đáp án | Có ít nhất một đáp án đúng | F1 của đáp án | Câu phải gửi lại |
|---|---|---|---|---|---|
| 1-hop EN | 100.00 | 94.40 | 99.80 | 97.84 | 0.00 |
| 1-hop VI | 100.00 | 94.40 | 99.80 | 97.84 | 0.00 |
| 2-hop EN | 100.00 | 59.40 | 98.60 | 93.11 | 3.00 |
| 2-hop VI | 99.60 | 59.20 | 94.40 | 90.01 | 3.40 |
| 3-hop EN | 91.20 | 51.60 | 90.80 | 85.55 | 9.60 |
| 3-hop VI | 83.00 | 47.40 | 81.20 | 76.14 | 19.80 |

## Chất lượng bản dịch máy ban đầu

Kết quả soát tay 100 câu mỗi hop (seed 42) của bản dịch do Qwen tạo ra. Các số tiếng Việt ở trên dùng bản dịch đã được sửa sau đợt soát này.

| Tập | Đúng | Sai nghĩa | Sai tên thực thể | Không tự nhiên |
|---|---|---|---|---|
| 1-hop | 67 | 13 | 1 | 19 |
| 2-hop | 68 | 10 | 0 | 22 |
| 3-hop | 69 | 8 | 1 | 22 |
