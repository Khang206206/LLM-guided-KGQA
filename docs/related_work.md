# Related Work: hỏi đáp nhiều bước trên KG có LLM dẫn đường

Tài liệu nền cho mục Related Work của báo cáo và cho việc chọn baseline.

> **Quy ước số liệu.** Mọi con số đều kèm nguồn: **[PPRR-T1]** / **[PPRR-T3]** là Table 1 / Table 3 trong bài PPRR, **[tự báo cáo]** là số do chính tác giả công bố. Số trích từ bảng của bài khác có thể lệch so với bài gốc (xem [§5](#5-lưu-ý-khi-so-sánh-số-liệu)). Metric mặc định là **Hits@1 (%)**.

---

## 1. Phạm vi và phân loại

Project chỉ xét ba hướng sau và thuộc **nhóm C**, theo hướng PPRR.

| Nhóm | Ý tưởng chính | Vai trò của LLM | Cần train |
|---|---|---|---|
| **A. Embedding / GNN** | Chiếu câu hỏi và entity vào cùng không gian vector, hoặc lan truyền điểm trên đồ thị | Không dùng | Có (model nhỏ) |
| **B. RL đi trên KG** | Agent chọn relation/entity từng hop, nhận reward khi tới đáp án | Không dùng | Có (policy nhỏ) |
| **C. LLM + RL** | LLM cung cấp reward, gợi ý hành động hoặc kế hoạch cho agent RL | Lúc train (PPRR: chỉ lúc train) | Có (policy nhỏ) |

Nhóm C chỉ cần LLM ở giai đoạn train (với PPRR là chạy offline một lần). Lúc suy luận chỉ dùng policy nhỏ, nên cả pipeline vừa với GPU T4.

---

## 2. Bảng tổng hợp

| Phương pháp | Venue | Nhóm | Ý tưởng chính | Dataset chính | Code |
|---|---|---|---|---|---|
| KV-MemNN (Miller et al.) | EMNLP 2016 | A | Bộ nhớ key–value, đọc nhiều lượt | WikiMovies, WebQSP | — |
| IRN (Zhou et al.) | COLING 2018 | A | Dự đoán relation từng hop, đường suy luận truy vết được | **PathQuestion** (tạo ra dataset này) | [zmtkeke/IRN](https://github.com/zmtkeke/IRN) |
| EmbedKGQA (Saxena et al.) | ACL 2020 | A | Chấm điểm đáp án trong không gian embedding KG (ComplEx) | MetaQA, WebQSP | [malllabiisc/EmbedKGQA](https://github.com/malllabiisc/EmbedKGQA) |
| TransferNet (Shi et al.) | EMNLP 2021 | A | Lan truyền điểm entity qua các relation được kích hoạt | MetaQA, WebQSP, CWQ | [shijx12/TransferNet](https://github.com/shijx12/TransferNet) |
| MINERVA (Das et al.) | ICLR 2018 | B | Agent RL (LSTM + REINFORCE) đi trên KG | Hoàn thiện KG | [shehzaadzd/MINERVA](https://github.com/shehzaadzd/MINERVA) |
| MultiHopKG (Lin et al.) | EMNLP 2018 | B | Reward shaping bằng ConvE + action dropout | Hoàn thiện KG | [salesforce/MultiHopKG](https://github.com/salesforce/MultiHopKG) |
| SRN (Qiu et al.) | WSDM 2020 | B | RL cho KGQA với giám sát yếu, reward shaping theo tiềm năng | PQ, PQL, MetaQA | — |
| ARN (Cui et al.) | Inf. Sciences 2023 | B | Đưa "anticipation embedding" (từ KGE) vào state | PQ, PQL, MetaQA | — |
| CRF (Zhang & Zhao) | COLING 2025 | C | LLM tạo reward trung gian và chấm điểm hành động | PQ, MetaQA | — |
| **PPRR** (Li et al.) | Findings ACL 2026 | C | LLM tách câu hỏi con (chỉ lúc train) → reward theo hop + LEGAT lookahead | PQ, PQL, MetaQA | Không công bố |

---

## 3. Số liệu trên các dataset của project

Hits@1, theo [PPRR-T1]:

| Phương pháp | Nhóm | PQ-Mix | PQ-3H | PQL-Mix | PQL-3H | MetaQA-3H |
|---|---|---|---|---|---|---|
| KV-MemNN | A | 79.4 | 85.2 | 63.4 | 68.6 | 53.8 |
| IRN | A | 83.3 | 85.8 | 61.8 | 62.4 | 35.6 |
| EmbedKGQA | A | – | – | – | – | 94.8 |
| SRN | B | 89.2 | 89.3 | 77.5 | 78.3 | 75.2 |
| ARN | B | 90.6 | 93.7 | 94.2 | 95.0 | 97.0 |
| CRF | C | 95.7 | 97.1 | – | – | 99.2 |
| **PPRR** | C | **96.9** | **98.5** | **98.1** | **99.2** | **99.5** |

Ablation của PPRR [PPRR-T3]:

| Biến thể | PQ | PQL | MetaQA-3H | Số bước TB |
|---|---|---|---|---|
| PPRR đầy đủ | 98.5 | 99.2 | 99.5 | 1.93 |
| bỏ tách câu hỏi con (w/o PP) | 94.9 | 95.5 | 96.4 | 2.16 |
| bỏ LEGAT | 96.8 | 97.0 | 97.7 | 2.09 |

> Table 3 đặt tiêu đề cột là "PQ Mix / PQL Mix", nhưng số liệu (98.5 / 99.2) trùng với cột **3H** ở Table 1. Nhiều khả năng bài báo ghi nhầm tiêu đề. Khi trích dẫn nên dùng Table 1.

---

## 4. Ghi chú từng phương pháp

### Nhóm A: Embedding / GNN

- **IRN** (Zhou et al., 2018). Suy luận từng hop: mỗi bước dự đoán một relation và cập nhật trạng thái câu hỏi. Bài này **tạo ra PathQuestion**. Số liệu thấp trên PQL và MetaQA cho thấy hạn chế của cách dự đoán relation thuần.
- **EmbedKGQA** (Saxena et al., ACL 2020). Dùng embedding ComplEx và chấm điểm `(topic, câu hỏi, ứng viên)`. Không cần duyệt đường đi, nhưng không cho đường suy luận diễn giải được.
- **TransferNet** (Shi et al., EMNLP 2021). Lan truyền điểm qua các relation được kích hoạt bởi từng phần của câu hỏi; khả vi và minh bạch. Tác giả báo **100%** trên MetaQA 2-hop và 3-hop [tự báo cáo]. Đây là baseline nhóm A mạnh nhất trên MetaQA.

### Nhóm B: RL đi trên KG

- **MINERVA** (Das et al., ICLR 2018). Agent RL đầu tiên được dùng rộng rãi để đi trên KG, với policy LSTM và REINFORCE. Bài này giải bài toán hoàn thiện KG, nhưng là nền của cả nhóm B.
- **MultiHopKG** (Lin, Socher, Xiong, EMNLP 2018). Thêm **reward shaping bằng ConvE** (đích sai vẫn nhận điểm mềm) và **action dropout** (tránh bám vào một đường sai). PPRR dùng lại ý tưởng reward mềm này. Đây là **repo tham khảo chính** cho phần agent.
- **SRN** (Qiu et al., WSDM 2020). Áp dụng RL cho KGQA nhiều bước với giám sát yếu (chỉ có đáp án), dùng reward shaping theo tiềm năng. Đây là baseline RL kinh điển trên PQ/PQL.
- **ARN** (Cui et al., 2023). Thêm "anticipation embedding" (dự đoán đáp án từ KGE) vào state để có định hướng toàn cục. PPRR so sánh trực tiếp: ARN hướng tới đáp án, còn LEGAT chấm điểm từng hành động.

### Nhóm C: LLM + RL

- **CRF** (Zhang & Zhao, COLING 2025). Dùng LLM **tạo reward trung gian** và **chấm điểm hành động ứng viên**. Đây là tiền thân trực tiếp của PPRR.
  - Hạn chế, theo PPRR: hướng dẫn chỉ gián tiếp, chấm sau khi đã chọn hành động.
  - Hạn chế, nhận xét của ta: nếu LLM được gọi trong vòng rollout thì chi phí train trên T4 rất lớn.
- **PPRR** (Li et al., Findings ACL 2026). Bài tham khảo chính của project; ánh xạ sang code xem [docs/README.md](README.md).
  - LLM (GPT-4) tách câu hỏi thành câu hỏi con, và chỉ chạy lúc train.
  - Reward theo hop = cos(relation đã chọn, relation khớp nhất với câu hỏi con).
  - Policy dùng **LEGAT** (graph attention có điểm lookahead, được giám sát bằng MSE).
  - Train bằng REINFORCE, encoder BERT, embedding ConvE, trên 2× A40.

---

## 5. Lưu ý khi so sánh số liệu

- **Split khác nhau.** PathQuestion không có split chính thức.
  - PPRR dùng PQ-Mix 5691 / 704 / 711 và PQL-Mix 2101 / 260 / 264 (Appendix A).
  - Project này chia ngẫu nhiên 8:1:1 (seed 42), được 5684 / 711 / 711 và 2099 / 262 / 264.
  
  Hai cách chia gần nhau nhưng không trùng, nên khi so sánh phải ghi rõ.
- **Số chạy lại khác số tự báo cáo.** Số của các baseline lấy từ [PPRR-T1] là số trích lại; khi có thể nên đối chiếu với bài gốc.
- **Điều kiện chạy khác nhau.** PPRR dùng GPT-4 và 2× A40, còn ta dùng Qwen2.5-7B và T4. Trong báo cáo nên tách hai nhóm số liệu: "chạy lại cùng điều kiện T4" và "số tham khảo từ bài báo".

---

## 6. Baseline cho project

Mọi baseline chạy trong cùng điều kiện T4:

1. **LLM-only** (Qwen2.5-7B, không dùng KG): đã có `scripts/run_llm_only.py`. Cho thấy KG đóng góp bao nhiêu.
2. **RL thuần** (nhóm B, kiểu MultiHopKG/SRN): chính là PPRR khi tắt cả câu hỏi con lẫn LEGAT.
3. **Hai ablation** (nhóm C): bỏ tách câu hỏi con (w/o PP), bỏ LEGAT.
4. **Model đầy đủ.**

---

## 7. Việc cần làm với tài liệu này

- [ ] Đọc kỹ CRF (COLING 2025): cách tạo reward bằng LLM, để làm rõ khác biệt so với PPRR.
- [ ] Kiểm tra số liệu gốc (tự báo cáo) của SRN và ARN trên PQ/PQL; hiện số đang lấy từ [PPRR-T1].
- [ ] Chuyển phần này thành văn xuôi cho mục Related Work của báo cáo.

---

## Tài liệu tham khảo

- Miller, A. et al. 2016. *Key-Value Memory Networks for Directly Reading Documents.* EMNLP.
- Zhou, M., Huang, M., Zhu, X. 2018. *An Interpretable Reasoning Network for Multi-Relation Question Answering.* COLING.
- Saxena, A., Tripathi, A., Talukdar, P. 2020. *Improving Multi-hop Question Answering over Knowledge Graphs using Knowledge Base Embeddings.* ACL.
- Shi, J. et al. 2021. *TransferNet: An Effective and Transparent Framework for Multi-hop Question Answering over Relation Graph.* EMNLP.
- Das, R. et al. 2018. *Go for a Walk and Arrive at the Answer: Reasoning Over Paths in Knowledge Bases using Reinforcement Learning.* ICLR. (MINERVA)
- Lin, X. V., Socher, R., Xiong, C. 2018. *Multi-Hop Knowledge Graph Reasoning with Reward Shaping.* EMNLP.
- Qiu, Y. et al. 2020. *Stepwise Reasoning for Multi-Relation Question Answering over Knowledge Graph with Weak Supervision.* WSDM.
- Cui, H. et al. 2023. *Incorporating Anticipation Embedding into Reinforcement Learning Framework for Multi-hop Knowledge Graph Question Answering.* Information Sciences 619. (ARN)
- Zhang, Z., Zhao, W. 2025. *A Collaborative Reasoning Framework Powered by Reinforcement Learning and Large Language Models for Complex Questions Answering over Knowledge Graph.* COLING. (CRF)
- Li, X. et al. 2026. *Progressive Planning and Reinforced Reasoning: Large Language Model-Guided Multi-hop Question Answering over Knowledge Graph.* Findings of ACL. [PDF](https://aclanthology.org/2026.findings-acl.1147.pdf) (PPRR)
