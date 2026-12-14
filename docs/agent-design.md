# Thiết kế K5: agent RL-only đi trên KG

## 1. Mục tiêu

Agent nhận câu hỏi và thực thể chủ đề, đi tối đa 3 bước trên KG, học bằng REINFORCE với thưởng 0/1. Đây là baseline `rl-only` của báo cáo và là khung để tuần 2 gắn ConvE, thưởng theo câu hỏi con, rồi LEGAT. Agent là đường găng của project.

**Xong K5 khi:** `python scripts/train_agent.py --dataset pq-mix --steps N` train được, lưu và chạy tiếp được từ checkpoint, đánh giá trên dev, ghi một dòng `rl-only` (seed 0) vào `results.csv`, và Hits@1 cao hơn rõ rệt so với hai mốc tầm thường ở mục 7.

**Không làm trong K5:** nạp ConvE, thưởng mềm, thưởng theo hop, LEGAT, tune siêu tham số, 3 seed.

**Không chấp nhận:** dùng số hop của câu hỏi, gold path hoặc đáp án để chọn hành động lúc đánh giá; chọn checkpoint theo test.

## 2. Ràng buộc

- Train trên Kaggle T4 (fp16). Máy local chỉ có torch bản CPU: dùng cho test và chạy thử ngắn.
- Dùng lại `KnowledgeGraph` (nguồn id duy nhất, quy ước chung với ConvE của Tùng), `load_qa`, `metrics.evaluate`, `results.log_result`, `load_config`.
- Lệnh trên chạy với `--dataset` bất kỳ: `pq-mix`, `pql-mix`, `metaqa-30k`.

## 3. Các cách đã cân nhắc (mã hóa câu hỏi, Eq. 4–6)

| Cách            | Mô tả                                                                                            | Đổi lại                                                                        |
| --------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------ |
| **A (đã chọn)** | `multilingual-e5-small` đóng băng, lấy vector từng token, lưu sẵn; train phần chiếu và attention | Đúng cấu trúc Eq. 4–6, nhanh, dùng được cho tiếng Việt; khác bài báo ở encoder |
| B               | GloVe 300d + Transformer 2 lớp 4 head, train từ đầu (như bài báo)                                | Sát bài báo; GloVe không có tiếng Việt                                         |
| C               | Một vector e5 cho cả câu, không attention                                                        | Đơn giản; bỏ một thành phần của bài báo                                        |

Khang chọn A ngày 09/12.

## 4. Thành phần

| File | Làm gì | Giao diện chính |
|---|---|---|
| `src/kgqa/encoders/text_encoder.py` | thêm `encode_tokens` và bộ nhớ token theo template | `list[str]` → `(tokens [N, L, 384], mask [N, L])` |
| `src/kgqa/agent/env.py` | bảng hành động dạng tensor, BFS reachability, duyệt KG đầy đủ cho F1 | `actions(entities)` → `(rel, ent, mask)` cỡ `B×K` (`K ≤ max_actions`) |
| `src/kgqa/agent/policy.py` | LSTM lịch sử, attention theo relation, chấm điểm hành động, hàm nạp KGE | trạng thái + ứng viên → `log_probs [B, K]` |
| `src/kgqa/agent/rollout.py` | lấy mẫu đường đi (train), REINFORCE loss, beam search (đánh giá) | hàm thuần, không phụ thuộc file, không đọc config |
| `src/kgqa/agent/reward.py` | giữ nguyên; K5 chỉ dùng `terminal_reward` dạng 0/1 | `terminal_reward(pred, answers)` → `0.0 \| 1.0` |
| `scripts/train_agent.py` | vòng train, mốc kiểm chứng, đánh giá dev, checkpoint, ghi `results.csv` | `--config --dataset --steps --seed --resume` |
| `configs/agent/rl_only.yaml` | kế thừa `pprr.yaml`, tắt `use_planner_reward`, `use_legat` | YAML config cho `load_config` |

### 4.1. Mã hóa câu hỏi & bộ nhớ token (`text_encoder.py`)
- **Che thực thể chủ đề:** dùng `question_template(ex)` đã có sẵn trong `src/kgqa/data/qa.py` (thay `topic_entity` bằng `<E>`). Khi nạp dữ liệu, log tỷ lệ câu không chứa `topic_entity` khớp nguyên văn để kiểm chứng dữ liệu.
- **Lấy vector từng token:**
  - `TextEncoder.encode_tokens(self, texts: list[str], kind: str = "query", batch_size: int = 256, max_length: int = 64) -> tuple[torch.Tensor, torch.Tensor]`
  - Gọi trực tiếp `self.model[0].tokenizer` và `self.model[0].auto_model` dưới `torch.no_grad()` để lấy `last_hidden_state` (`[N, L, 384]`) và `attention_mask` (`[N, L]`, `bool`) trước tầng pooling.
  - Giữ `query_prefix` (`"query: "`) từ config khi đưa qua `multilingual-e5-small` để đúng phân phối pretraining. Đảm bảo mỗi câu luôn có ít nhất 1 token `mask = True`.
- **Bộ nhớ token in-memory (`QuestionBank`):**
  - Dataclass `QuestionBank(tokens: Float16Tensor[U, L, 384], mask: BoolTensor[U, L], template2idx: dict[str, int])`:
    - `QuestionBank.build(examples, encoder, batch_size=256, max_length=64) -> QuestionBank`: deduplicate toàn bộ `train + dev` theo `question_template(ex)`, mã hóa một lần và giữ trong RAM/VRAM.
    - `index_examples(examples) -> list[int]`: ánh xạ từng `QAExample` sang `q_idx: int`.
    - `to(device) -> QuestionBank` và `gather(q_indices: LongTensor[B_q]) -> tuple[Tensor, BoolTensor]`.
  - Với MetaQA-30k (`U ≈ 521`), toàn bộ bảng chiếm ~25 MB (PQ-Mix, 5.139 template: ~250 MB) → tra O(1), không chạy lại E5 trong lúc train và không cần cache đĩa ở K5.

### 4.2. Môi trường (`env.py`)
- **Quy ước ID đặc biệt (giữ nguyên ID của `KnowledgeGraph` để khớp ConvE tuần 2):**
  - Entity thật: `0 .. E-1`; Relation thật (đã gồm `_inv`): `0 .. R-1`.
  - ID đặc biệt đặt ở **cuối bảng** (thuộc tính của `KGEnv`):
    - `no_op_rel = R` (đứng yên để câu ít hop dừng sớm)
    - `pad_rel = R + 1`
    - `start_rel = R + 2` (đầu vào khởi tạo cho LSTM lịch sử ở bước `t = 0`)
    - `pad_ent = E`
- **Bảng cạnh dựng sẵn dạng tensor (`_build_action_tables(seed: int = 42)`):**
  - Ba tensor tĩnh kích thước `[E + 1, max_actions]` (`max_actions = 256`, hàng `pad_ent` toàn pad): `action_rel` (mặc định `pad_rel`), `action_ent` (mặc định `pad_ent`), `action_mask` (`bool`).
  - Cột `0` của mọi entity `e < E` luôn là `(no_op_rel, e)` với `mask = True`.
  - Node có hơn `max_actions - 1` cạnh: **sắp xếp `kg.neighbors(e)` theo `(r, t)` trước**, rồi lấy mẫu ngẫu nhiên cố định bằng `np.random.default_rng(seed + e)`, dùng chung một bảng cho cả train và đánh giá. Không dùng đáp án để chọn cạnh.
- **Giao diện `KGEnv`:**
  - `to(device: torch.device) -> KGEnv`: chuyển 3 tensor bảng cạnh lên thiết bị.
  - `actions(entities: LongTensor[B]) -> tuple[LongTensor, LongTensor, BoolTensor]`: tra bảng theo `entities`, tính `K_batch = max(1, int(mask.sum(-1).max()))` và cắt gọn chiều cuối về `[:, :K_batch]` (`K_batch ≤ 256`) để tăng tốc trên PQ-Mix / PQL-Mix.
  - Luôn đi `max_hops = 3` bước.
  - `count_unreachable(examples: list[QAExample]) -> tuple[int, int]`: chạy BFS đúng `max_hops` bước trên **bảng cạnh đã cắt** từ `topic_entity`, trả về `(num_unreachable, total)`.
  - `follow_relation_path(topic_entity: int, rel_path: list[int]) -> set[int]`: duyệt chuỗi relation trên **`self.kg` đầy đủ** (chưa cắt cạnh) để lấy tập đáp án cho F1; khi gặp `no_op_rel` giữ nguyên tập thực thể hiện tại.

### 4.3. Policy (`policy.py`)
- **Kiến trúc & kích thước (khớp `pprr.yaml` và `conve.yaml`):**
  - `PolicyNet(num_entities, num_relations, pad_ent, pad_rel, start_rel, max_hops=3, q_dim=384, entity_dim=200, relation_dim=200, history_dim=200, hidden_dim=256, legat_dim=200)`.
  - `entity_emb`: `nn.Embedding(E + 1, 200, padding_idx=pad_ent)`.
  - `relation_emb`: `nn.Embedding(R + 3, 200, padding_idx=pad_rel)`. Khởi tạo ngẫu nhiên, học được trong K5.
  - **Phép chiếu câu hỏi theo bước (Eq. 4):** `q_projs = nn.ModuleList([nn.Linear(384, 200) for _ in range(max_hops)])`, qua `project_questions(step, q_tokens) -> Tensor[B_q, L, 200]` tính `q^(t) = tanh(q_projs[step](q_tokens))` ở mức **câu hỏi gốc** (không nhân 20 rollout).
  - **Lịch sử `h_t`:** `history_lstm = nn.LSTMCell(200, 200)` (đúng mục 3.2 bài báo):
    - `init_history(batch_size, device) -> tuple[Tensor, Tensor]`: nạp `start_rel` qua `history_lstm` từ trạng thái `(zeros, zeros)` để trả `(h_0, c_0)` sẵn sàng cho bước `t = 0`.
    - `update_history(rel_ids, state) -> tuple[Tensor, Tensor]`: cập nhật `(h_{t+1}, c_{t+1})` từ embedding của relation vừa chọn.
  - **Attention theo từng cặp `(câu, relation)` duy nhất (`_attend_question`, Eq. 5–6):**
    - Trong mỗi bước `t`, gom các cặp `(q_local_idx, rel_id)` duy nhất trên các vị trí `mask = True` bằng `torch.unique(q_idx * num_rels_total + rel, return_inverse=True)`.
    - Tính điểm attention `dot(q^(t)[u_q], rel_emb[u_r]) / sqrt(200)` (chỉ trên `M` cặp duy nhất thay vì `B × K`), mask token padding bằng `-inf`, `softmax` theo `L` rồi tổng có trọng số thành `u_q_t [M, 200]`.
  - **Điểm hành động (`step`, Eq. 11):**
    - `step(step, h_t, q_proj, q_mask, q_batch_idx, rel_ids, ent_ids, action_mask, g_t=None, action_dropout=0.0) -> tuple[Tensor, BoolTensor]` trả `(log_probs [B, K], eff_mask [B, K])`.
    - Tách tuyến tính `W_d([h_t; q_t; g_t]) = W_dh(h_t) + W_dq(q_t) + W_dg(g_t) + b_d` (`600 → 256`): tính `W_dq(u_q_t)` ngay trên `[M, 256]` rồi gather về `[B, K, 256]` bằng `inverse`, cộng broadcast với `(W_dh(h_t) + W_dg(g_t))[:, None, :]`.
    - Trong K5, `g_t = None` sẽ dùng tensor toàn `0` cỡ `[B, 200]` (chỗ sẵn của LEGAT tuần 2).
    - Qua `ReLU` → `W_c: Linear(256, 400)` → nhân vô hướng với vector hành động `[rel_emb; ent_emb]` (`[B, K, 400]`) → `logits [B, K]`.
- **An toàn số học cho `fp16` & `action_dropout`:**
  - `action_dropout = 0.1` chỉ áp dụng khi `self.training` và chỉ trên các cột `k >= 1`; **không bao giờ drop cột `0` (`NO_OP`)** để đảm bảo luôn có ít nhất 1 hành động hợp lệ.
  - Ép `logits = logits.float()` trước khi `masked_fill(~eff_mask, -1e9)` và `F.log_softmax(logits, dim=-1)`.
- **Ghi chú tuần 2:** K5 không nạp ConvE. `entity_emb` và `relation_emb` dùng đúng id của `KnowledgeGraph` nên tuần 2 chỉ cần gán trọng số theo tên; hàm nạp sẽ viết ở tuần 2.

### 4.4. Rollout & Beam search (`rollout.py`)
Module thuần hàm, không đọc file hay config:
- **Kiểu dữ liệu trả về:**
  - `@dataclass class RolloutBatch`: `final_entities [B]`, `log_probs [B, T]`, `entropies [B, T]`, `rel_paths [B, T]`, `ent_paths [B, T]`.
  - `@dataclass class BeamResult`: `ranked_entities: list[int]`, `ranked_scores: list[float]`, `best_rel_path: list[int]`, `best_ent_path: list[int]`, `best_score: float`, `predicted_entities: set[int]`.
- **`sample_rollouts(env, policy, q_tokens, q_mask, topic_entities, num_rollouts=20, max_hops=3, action_dropout=0.1) -> RolloutBatch`:**
  - Mở rộng `topic_entities` bằng `repeat_interleave(num_rollouts)` (`B = B_q * num_rollouts`), giữ chỉ số `q_batch_idx [B]` để không nhân bản `q_tokens` 20 lần.
  - Ở mỗi bước `t`, gọi `policy.step(...)` lấy `(log_probs, eff_mask)`, lấy mẫu hành động theo `log_probs`, tính entropy an toàn tránh `0 * (-inf)`:
    `entropy = -(probs * log_probs.masked_fill(~eff_mask, 0.0)).sum(dim=-1)`.
- **`reinforce_loss(batch, step_rewards, baseline, gamma=0.95, entropy_beta=0.02) -> tuple[Tensor, dict[str, float]]`:**
  - Nhận ma trận `step_rewards [B, T]` (trong K5 chỉ cột `T - 1` chứa `terminal_reward ∈ {0, 1}`, các cột trước bằng `0`; tuần 2 chỉ cần điền thêm thưởng theo hop vào cột `0..T-2`).
  - Tính discounted return `G_t = sum_{k=t}^{T-1} gamma^(k-t) * r_k`; với K5 tương đương `G_t = gamma^(T - 1 - t) * R_T`; advantage `A_t = G_t - baseline`.
  - `pg_loss = -(advantage.detach() * log_probs).sum(dim=1).mean()`, `entropy = entropies.sum(dim=1).mean()`, `total_loss = pg_loss - entropy_beta * entropy`. Trả `(total_loss, {"loss", "pg_loss", "entropy"})`.
- **`beam_search(env, policy, q_tokens, q_mask, topic_entities, beam_size=32, max_hops=3) -> list[BeamResult]`:**
  - Bước `t = 0`: mở rộng từ `topic_entities [B_q]`, lấy top `min(beam_size, K_0)`, pad các beam thiếu với `score = -inf`.
  - Bước `t = 1..T-1`: cộng tích lũy `beam_scores[:, :, None] + log_probs`, flatten `[B_q, beam_size * K_t]`, lấy `topk(beam_size)` và gather lại `cur_ent`, `(h, c)` của LSTM, `rel_paths`, `ent_paths`.
  - Kết thúc: gom beam theo `final_entity`, lấy `max(score)` làm điểm của thực thể để xếp hạng `ranked_entities`; lấy `best_rel_path` của beam đứng #1 chạy `env.follow_relation_path` trên KG đầy đủ để lấy tập `predicted_entities` cho F1.

### 4.5. Train, Config, Dữ liệu & Checkpoint (`train_agent.py`, `configs/agent/rl_only.yaml`)
- **Config `configs/agent/rl_only.yaml`:**
  ```yaml
  base: configs/agent/pprr.yaml
  method: rl-only
  use_planner_reward: false
  use_legat: false
  max_actions: 256
  baseline_decay: 0.05
  grad_clip: 5.0
  eval_every: 1
  log_every: 50
  ```
- **Tổ chức `Dataset` & `DataLoader` (trong `train_agent.py`):**
  - `QADataset(Dataset)`: mỗi phần tử gồm `(q_idx: int, topic_ent: int, answer_ids: set[int], ex_idx: int)`.
    - Tập `train`: lọc trước các câu có `topic_entity in kg.entity2id` (ghi log số câu bị bỏ qua nếu > 0).
    - Tập `dev`: giữ nguyên toàn bộ danh sách câu hỏi gốc để `metrics.evaluate` chấm đủ; các câu có `topic_entity` ngoài KG nhận dự đoán rỗng thay vì crash.
  - `collate_qa(batch)`: trả dict `{"q_idx": LongTensor[B_q], "topic_ent": LongTensor[B_q], "answers": list[set[int]], "ex_idx": list[int]}`.
  - `DataLoader`: `batch_size = cfg["batch_size"]`, `num_workers = 0` (vì `QuestionBank` nằm sẵn trong RAM/VRAM, tránh overhead đa tiến trình trên Windows/Kaggle), `drop_last = False`; tập train bật `shuffle = True` với `generator = torch.Generator().manual_seed(seed)`, tập dev để `shuffle = False`.
- **Các hàm chính trong `train_agent.py`:**
  - `evaluate_baselines(env, examples, seed) -> dict[str, dict]`: tính 2 mốc `stay`, `random_walk` và `unreachable_dev`.
  - `evaluate_policy(env, policy, bank, examples, q_indices, cfg, device) -> tuple[dict, list[dict]]`: chạy `beam_search` trên dev theo batch, quy đổi id → tên thực thể/relation, gọi `metrics.evaluate`, trả `(metrics, prediction_records)`.
  - `save_checkpoint(path, ...)` và `load_checkpoint(path, ...)`.
  - `train(cfg, args) -> None`: vòng train chính.
- **Siêu tham số & tối ưu hóa:**
  - REINFORCE với moving-average baseline `b = (1 - baseline_decay) * b + baseline_decay * mean(R)`, `entropy_beta = 0.02`, `action_dropout = 0.1`, `num_rollouts = 20`, `gamma = 0.95`, `grad_clip = 5.0`.
  - `batch_size = 128`, `lr = 0.001` theo `pprr.yaml` (bài báo dùng `32` và `0.0001`; ghi khác biệt này vào báo cáo).
  - AMP `fp16` (`torch.amp.autocast` + `GradScaler`) tự động bật khi `cfg["fp16"]` và có CUDA, tự động tắt trên CPU.
- **Tần suất & định dạng in log:**
  - Trong vòng train: in 1 dòng mỗi `log_every = 50` optimizer step, và luôn in ở step cuối cùng của mỗi epoch hoặc step cuối của `--steps N`:
    `[epoch E/N | step S] loss=... pg=... ent=... reward=... baseline=... (Xs)`
  - Cuối mỗi `eval_every = 1` epoch (hoặc ngay sau khi dừng `--steps N`): in `dev Hits@1`, `dev F1`, breakdown theo hop (`by_hop` nếu có), `best_dev_hits1`, và thông báo khi cập nhật `best.pt`.
- **CLI & luồng chạy:**
  - `python scripts/train_agent.py --config configs/agent/rl_only.yaml --dataset <name> [--steps N] [--seed K] [--resume]`
  - `--seed` ghi đè `seed` trong config (báo cáo K5 chạy `--seed 0`).
  - `--steps N` dùng để chạy thử (dừng sau đúng `N` optimizer step, lưu checkpoint rồi đánh giá dev); không có thì chạy đủ `epochs`.
- **Checkpoint & đầu ra** lưu tại `${KGQA_OUTPUT_DIR}/agent/<dataset>/<method>/seed<k>/`:
  - `last.pt` (cập nhật mỗi epoch hoặc khi dừng `--steps`) và `best.pt` (chỉ cập nhật khi **dev Hits@1** tăng — tuyệt đối không dùng `test`).
  - Nội dung checkpoint: `model`, `optimizer`, `scaler`, `baseline`, `global_step`, `epoch`, `best_dev_hits1`, `rng_state` (`python`, `numpy`, `torch`; không lưu RNG của CUDA), `entity2id`, `relation2id`, `config`.
  - Sau khi xong vòng train: nạp `best.pt`, đánh giá trên `dev`, ghi `predictions_dev.jsonl`, và gọi `results.log_result("rl-only", dataset, "dev", metrics, notes=f"seed={seed};steps={global_step}")`.

### 4.6. Đánh giá
- Beam search rộng `32`; điểm một thực thể là log-xác suất đường tốt nhất tới nó.
- **Hits@1** trên thực thể đứng đầu (metric chính, như bài báo), tính qua `metrics.evaluate`.
- **F1** trên tập đáp án dự đoán: lấy chuỗi relation của beam tốt nhất, đi theo chuỗi đó trên KG đầy đủ qua `env.follow_relation_path` và lấy mọi thực thể tới được (fallback về `[top_entity]` nếu rỗng).
- Không loại thực thể chủ đề khỏi dự đoán: nó là đáp án đúng ở 33% câu PQL.
- Ghi `predictions_<split>.jsonl` mỗi dòng gồm `{"id", "ranked", "predicted", "best_path", "best_score"}` (tương thích ngược với `scripts/evaluate.py` và dùng để phân tích lỗi).

## 5. Những lựa chọn bài báo không nêu

`NO_OP`, giới hạn 256 cạnh, moving-average baseline (`baseline_decay = 0.05`), entropy (`0.02`), action dropout (`0.1`, không drop `NO_OP`), số rollout (`20`), độ rộng beam (`32`), gradient clipping (`5.0`), `hidden_dim = 256` giữa `W_d` và `W_c`, chia `1/sqrt(d)` trong attention Eq. 5, cách tính F1 theo đường relation trên KG đầy đủ, và từ che `<E>` cho thực thể chủ đề: do ta đặt (bài báo và MultiHopKG đều không che). Ngoài ra policy không nhận thực thể hiện tại trong trạng thái (`g_t = 0`), khác một phần với Eq. 11; nếu test học được fail thì khởi tạo LSTM bằng embedding thực thể chủ đề. Tất cả cần ghi vào mục "khác biệt so với PPRR".

## 6. Test (CPU, KG vài node — `tests/test_agent.py`)
Dùng KG đồ chơi 5–10 node và dummy token tensor (không cần tải E5) để chạy nhanh trên CPU:
1. **Môi trường:** có `_inv` và cột 0 luôn là `NO_OP`; ID đặc biệt nằm sau `0..E-1` / `0..R-1`; cắt cạnh đúng `max_actions` và ổn định 100% giữa các lần khởi tạo với seed 42; `count_unreachable` và `follow_relation_path` đúng.
2. **Policy:** cạnh bị che có xác suất `0`; tổng xác suất mỗi hàng bằng `1`; bật `action_dropout` không bao giờ ra `NaN`.
3. **Beam search:** trên KG nhỏ với trọng số biết trước, tìm đúng đường tối ưu và `follow_relation_path` trả đủ tập đáp án.
4. **Học được:** trên KG đồ chơi 3–5 câu (1–3 hop), REINFORCE học đạt `Hits@1 = 100%` trên CPU.
5. **Checkpoint:** lưu rồi `--resume` khôi phục đúng trọng số, `baseline`, `global_step` và cho cùng kết quả beam search.

## 7. Mốc để biết agent có học
Trước khi vào vòng train, script tính và in kèm trên cùng tập dev:
1. **Đứng yên (`stay`):** luôn trả `ranked = [topic_entity]`, `predicted = [topic_entity]` (PQL sẽ cao bất thường vì lý do ở mục 4.6).
2. **Đi ngẫu nhiên (`random_walk`):** đi ngẫu nhiên 3 bước trên `KGEnv` với seed cố định.
3. **Tỷ lệ mất đường vì cắt cạnh (`unreachable_dev`):** số câu và % câu dev không còn đáp án đi tới được sau giới hạn `max_actions = 256`.

Số PPRR trích SRN (RL thuần) đạt 89,2 Hits@1 trên PQ-Mix chỉ để tham chiếu, không phải điều kiện của K5: SRN khác kiến trúc và cách chia dữ liệu.

## 8. Thứ tự triển khai
1. `env.py` + `text_encoder.py` (`encode_tokens`, `QuestionBank`) + test môi trường.
2. `policy.py` + `rollout.py` + test policy, beam search và toy REINFORCE overfit.
3. `configs/agent/rl_only.yaml` + `train_agent.py` + test checkpoint roundtrip.
4. Smoke test local CPU (`--dataset pq-mix --steps 10`), sau đó train full trên Kaggle T4.
