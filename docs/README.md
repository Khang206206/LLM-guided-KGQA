# docs/

| File | Nội dung |
|---|---|
| [`agent-design.md`](agent-design.md) | Thiết kế agent: môi trường, policy, reward, train, đánh giá |
| [`results.md`](results.md) | Kết quả chi tiết: F1, theo số hop, tiếng Việt, chất lượng planner |
| [`related_work.md`](related_work.md) | Tổng quan và số liệu của các phương pháp liên quan |

## Ánh xạ bài báo → code

Bài báo tham khảo: *Progressive Planning and Reinforced Reasoning: Large Language Model-Guided Multi-hop Question Answering over Knowledge Graph* ([PPRR, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1147.pdf)). Tác giả không công bố code.

| Thành phần trong bài báo | Trong repo | Khác biệt so với bài báo |
|---|---|---|
| GPT-4 tách câu hỏi con (§3.1) | `src/kgqa/planner/`, `scripts/run_planner.py` | Dùng Qwen2.5-7B-Instruct-AWQ, chạy offline một lần rồi lưu lại. LLM chọn relation từ danh sách relation có thật ở từng hop |
| Kiểm tra khớp KG với τ = 0.6, sai thì tách lại | `src/kgqa/planner/alignment.py` | Kiểm tra theo cấu trúc: đúng số hop, relation có trong danh sách, đường đi tới được thực thể. τ = 0, vì cosine của encoder không phân biệt được hop đúng và sai |
| MDP, reward theo hop và reward cuối (§3.2) | `src/kgqa/agent/env.py`, `pp.py`, `reward.py` | Reward theo hop so với relation mà planner chọn, trừ đi cosine trung bình; hệ số λ không giảm dần |
| Embedding ConvE và reward cuối mềm | `src/kgqa/kge/`, `src/kgqa/agent/kge_link.py` | Mô hình chính chỉ dùng ConvE để khởi tạo embedding; reward cuối là 0/1 |
| Policy và LEGAT (§3.3) | `src/kgqa/agent/policy.py`, `legat.py` | LEGAT chỉ dùng trong ablation |
| REINFORCE (§3.4) | `src/kgqa/agent/rollout.py`, `trainer.py` | Baseline tính riêng cho từng câu hỏi |
| Dữ liệu WebQSP, PQ, PQL, MetaQA | `scripts/prepare_*.py`, `sample_metaqa.py` | Không dùng WebQSP; MetaQA train trên 30.000 câu mỗi hop |
