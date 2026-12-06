# docs/

Báo cáo, hình kiến trúc, bảng kết quả.

## Ánh xạ bài báo → code

Tham khảo: *Progressive Planning and Reinforced Reasoning: LLM-Guided Multi-hop QA over KG* (PPRR, Findings ACL 2026). Bài báo không công bố code.

| Thành phần trong bài báo | Ở repo này | Khác biệt so với bài báo |
|---|---|---|
| GPT-4 phân rã câu hỏi thành câu hỏi con (§3.1) | `src/kgqa/planner/`, `scripts/run_planner.py` | Dùng Qwen2.5-7B-Instruct-AWQ chạy local trên T4, chạy offline một lần rồi cache |
| Kiểm tra khớp KG với τ=0.6, tách lại nếu không khớp | `planner/alignment.py` | LLM chọn relation từ danh sách relation có thật ở từng hop; kiểm tra thêm số hop và đường đi tới được thực thể. Encoder multilingual-e5-small thay BERT, nên cần tune lại τ |
| MDP: state, action, reward theo hop và reward cuối (§3.2) | `agent/env.py`, `agent/reward.py` | — |
| ConvE embedding + soft reward f(e0,q,eT) | `kge/` (tham khảo MultiHopKG) | — |
| Policy network + LEGAT lookahead (§3.3) | `agent/policy.py`, `agent/legat.py` | — |
| REINFORCE (§3.4) | `scripts/train_agent.py` | — |
| Ablation w/o PP, w/o LEGAT (Table 3) | `configs/agent/ablation_*.yaml` | — |
| Dữ liệu: WebQSP, PQ, PQL, MetaQA | MetaQA, PQ, PQL | Không dùng WebQSP |
