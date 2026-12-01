# data/

Dữ liệu **không** được commit (xem `.gitignore`). Trên Colab/Kaggle, đặt `KGQA_DATA_DIR` trỏ tới Google Drive hoặc `/kaggle/working/data` (notebook `00_setup_env` làm việc này).

```
data/
├── raw/
│   ├── PathQuestion/        # bash scripts/download_data.sh pathquestion  (từ github.com/zmtkeke/IRN)
│   └── MetaQA/              # bash scripts/download_data.sh metaqa        (mirror HF camazlucas/MetaQA)
│       ├── kb.txt
│       └── {1,2,3}-hop/vanilla/qa_{train,dev,test}.txt
└── processed/               # python scripts/prepare_*.py
    └── <subset>/            # metaqa-{1,2,3}hop, metaqa-mix, pq-{2h,3h,mix}, pql-{2h,3h,mix}
        ├── kb.tsv           # head \t relation \t tail
        ├── {train,dev,test}.jsonl
        └── subq_train.jsonl # cache của LLM planner (scripts/run_planner.py)
```

**Định dạng QA thống nhất** (`*.jsonl`, mỗi dòng một câu):
`{"id", "question", "topic_entity", "answers": [...], "hops", "gold_path": [relation...] | null}`
(`gold_path` chỉ có ở PathQuestion — dùng để đánh giá chất lượng phân rã câu hỏi của LLM.)

**MetaQA:** `gdown` không tải được thư mục Google Drive chính thức ([yuyuz/MetaQA](https://github.com/yuyuz/MetaQA)) vì có thư mục lồng nhau, nên script dùng mirror Hugging Face [`camazlucas/MetaQA`](https://huggingface.co/datasets/camazlucas/MetaQA). Mirror này có cùng layout với bản gốc. `prepare_metaqa.py` đối chiếu số câu train/dev/test với số liệu chính thức và in WARNING nếu lệch; ngày 2026-12-01 đã khớp đủ cả 3 hop. Nếu mirror bị gỡ, tải thủ công `kb.txt` và `{1,2,3}-hop/vanilla/qa_*.txt` từ Drive gốc.

**PathQuestion** không có split chính thức → chia ngẫu nhiên 8:1:1, seed 42 (như IRN).
