# Thiết kế agent

Agent nhận câu hỏi và thực thể chủ đề, đi 3 bước trên KG và trả về thực thể ở cuối đường. Policy được train bằng REINFORCE. Các biến thể dùng chung một code và chỉ khác nhau ở config:

| Tên trong kết quả | Config | Reward theo hop (PP) | Khởi tạo ConvE | LEGAT |
|---|---|---|---|---|
| `rl-only` | `rl_only.yaml` | – | – | – |
| `rl-only+conve` | `rl_only_conve.yaml` | – | ✓ | – |
| `rl+pp` | `ablation_no_legat.yaml` | ✓ | – | – |
| **`rl+pp+conve`** (mô hình chính) | `rl_pp_conve.yaml` | ✓ | ✓ | – |
| `pprr-full+conve` | `pprr_conve.yaml` | ✓ | ✓ | ✓ |
| `pprr-full` | `pprr.yaml` | ✓ | – | ✓ |
| `rl+legat` | `ablation_no_pp.yaml` | – | – | ✓ |

`rl-only`, `rl-only+conve`, `rl+pp`, `rl+pp+conve` và `pprr-full+conve` có trong bảng kết quả. Mọi config kế thừa siêu tham số từ `configs/agent/pprr.yaml`.

## 1. Môi trường (`env.py`)

- Mỗi bước, agent chọn một cạnh `(relation, thực thể)` đi ra từ thực thể hiện tại. Mọi triple đều có cạnh ngược `r_inv`.
- `NO_OP` là hành động đứng yên. Nhờ đó agent luôn đi đúng 3 bước mà vẫn trả lời được câu 1-hop và 2-hop.
- Mỗi thực thể giữ tối đa 256 hành động, kể cả `NO_OP`. Node có nhiều cạnh hơn được lấy mẫu ngẫu nhiên với seed cố định, không dùng đáp án. Script in tỷ lệ câu dev mất đường tới đáp án vì giới hạn này.
- Agent không được biết số hop, gold path hay đáp án khi đánh giá.

## 2. Policy (`policy.py`, `text_encoder.py`)

1. **Câu hỏi:** thay tên thực thể chủ đề bằng `<E>`, rồi mã hóa từng token bằng `multilingual-e5-small` đóng băng. Vector token được tính một lần và giữ trong bộ nhớ.
2. **Lịch sử:** một LSTM đọc các relation đã đi qua.
3. **Attention:** mỗi relation ứng viên có vector câu hỏi riêng, tính bằng attention trên các token.
4. **Điểm hành động:** kết hợp lịch sử, vector câu hỏi và trạng thái LEGAT (bằng 0 khi tắt LEGAT), rồi nhân vô hướng với `[embedding relation; embedding thực thể]`.

Khi tắt LEGAT, policy không nhận trực tiếp thực thể hiện tại. Vị trí chỉ thể hiện qua danh sách hành động hợp lệ.

**Khởi tạo ConvE (`kge_link.py`).** Embedding thực thể và relation được chép từ ConvE đã train trên toàn bộ triple của KG, sau đó vẫn được cập nhật khi train agent. ConvE không dùng câu hỏi hay đáp án.

**LEGAT (`legat.py`).** Hai lớp graph attention quanh thực thể hiện tại. Điểm của mỗi cạnh được giám sát bằng độ tương đồng giữa câu hỏi con tiếp theo và các relation đi ra từ thực thể kế tiếp.

## 3. Reward (`reward.py`, `pp.py`)

- **Reward cuối:** 1 nếu thực thể cuối là đáp án, ngược lại là 0.
- **Reward theo hop (PP):** ở hop `h`, reward là `λ · (cos(r_plan, r_chọn) − trung bình cos(r_plan, mọi relation))`, với `λ = 1`.
  - `r_plan` là relation mà planner chọn cho hop đó.
  - Trừ trung bình vì cosine giữa các tên relation đều cao (khoảng 0,85). Nếu không trừ, mọi relation đều được thưởng gần như nhau.
  - Câu hỏi không có kế hoạch hợp lệ nhận 0.

Planner chỉ dùng câu hỏi train, nên khi test agent không cần LLM.

## 4. Train (`rollout.py`, `trainer.py`)

- Mỗi câu hỏi lấy mẫu 20 đường đi. Baseline của REINFORCE là return trung bình của 20 đường đó, tính riêng cho từng bước. Baseline chung cho mọi câu hỏi (`baseline_mode: scalar`) từng làm một seed trên PQ bị kẹt.
- Entropy 0.02, action dropout 0.1 (không bao giờ bỏ `NO_OP`), `gamma` 0.95, Adam với `lr` 0.001, batch 128, 30 epoch.
- Train bằng fp16. Phép cập nhật `f_m` của LEGAT chạy ở fp32, vì ở các node nhiều cạnh giá trị vượt giới hạn của fp16.
- `last.pt` lưu mỗi epoch để chạy tiếp bằng `--resume`. `best.pt` được chọn theo Hits@1 trên dev, không dùng test.
- Trước khi train, script in hai mốc để biết agent có học hay không: luôn đứng yên (`stay`) và đi ngẫu nhiên (`random_walk`).

## 5. Đánh giá

- Beam search rộng 32. Điểm của một thực thể là log xác suất của đường tốt nhất dẫn tới nó.
- **Hits@1** tính trên thực thể đứng đầu.
- **F1** tính trên tập đáp án: lấy chuỗi relation của đường tốt nhất, đi theo chuỗi đó trên KG đầy đủ và lấy mọi thực thể tới được.
- Thực thể chủ đề không bị loại khỏi dự đoán, vì nó là đáp án đúng ở khoảng một phần ba số câu PQL.

Mỗi dòng trong `predictions_<split>_<dataset>.jsonl` gồm `id`, `ranked`, `predicted`, `best_path` và `best_score`.

## 6. Lựa chọn không có trong bài báo

Bài báo PPRR không nêu các chi tiết sau, nên project tự chọn: `NO_OP`, giới hạn 256 cạnh, baseline theo câu hỏi, hệ số entropy, action dropout, số rollout, độ rộng beam, gradient clipping, kích thước lớp ẩn, che tên thực thể chủ đề và cách tính F1.
