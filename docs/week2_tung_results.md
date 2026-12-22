# Tổng hợp kết quả Tuần 2 — Tùng (`tung/week2`)

- **Branch / Commit chạy thực nghiệm:** `tung/week2` (`adaa9ac`)
- **Link Drive lưu output của Tùng:** <https://drive.google.com/drive/folders/1SauC9uqWTNhdqWqDX_V5PUW6R2e6AcFu?usp=sharing>
- **Link Drive chung của nhóm (mục 2.2):** <https://drive.google.com/drive/folders/1v48gRpk9Z00KORYUE9dHW_WAvWZhM1x_>
- **Overleaf (T6):** <https://www.overleaf.com/project/6b1e5243bea801991c1f3b45/share#5804a7c57fa4b3a8918b5cc865e96d7075c488bee1827a49>

## 1. Danh mục file output (đã đóng gói chuẩn mục 2.2, kèm `run.log` commit `adaa9ac`)

| Hạng mục | File | Thư mục đích trên Drive chung | Ghi chú |
|---|---|---|---|
| T3a | `agent-rl-only-3seed-test.zip` (20.92 MB) | `agent/` | 15 file `predictions_test_*.jsonl` (9 ckpt `baseline=question`, `kge=0`), `rl_only_3seed_test_summary.md`, `results.csv` |
| T3b | `agent-rl-only-vi-zeroshot.zip` (0.89 MB) | `agent/` | 9 file `predictions_test_metaqa-*hop-vi.jsonl` (`method=rl-only-vi`), `rl_only_vi_zeroshot_summary.md`, `results.csv` |
| T4a | `llm-only-vi.zip` (0.04 MB) | `baselines/` | `outputs/llm_only/metaqa-{1,2,3}hop-vi/{predictions.jsonl,stats.json}`, `results.csv` (có dòng chuẩn `method=llm-only-vi`) |
| T4b | `planner-test-en-vi.zip` (0.10 MB) | `planner/` | `subq_test.jsonl` cho 500 câu EN & VI cùng ID (`metaqa-{1,2,3}hop`), `planner_test_en_vi.{md,json}` |
| T5 | `metaqa-vi-review.csv` | `translate_vi/` | Soát tay 300 câu MetaQA-vi (100 câu/tập, `seed=42`) theo 4 nhãn |

## 2. T1 — LEGAT (`src/kgqa/agent/legat.py`, `tests/test_legat.py`)

- Cài đặt đúng giao diện mục 2.5: `LEGAT(dim=200, layers=2, max_neighbors=32)`, `lookahead_targets(...)`, `lookahead_loss(...)`.
- Qua toàn bộ 7 unit test CPU: đúng shape, không rò mask, gradient chảy đủ về LEGAT và embeddings (giữ `grad=0` ở `padding_idx`), residual đúng khi node không có cạnh, đúng Eq. 10 (loại `NO_OP` và `pad_rel`), chạy ổn với `autocast`.
- Benchmark CPU với `B = 2560` (128 câu × 20 rollout), `K = 256`, `dim = 200`, `layers = 2`, `max_neighbors = 32`: **0.49s** (`forward + targets + backward`), delta RSS **+122.5 MB**.

## 3. T3a — Kết quả Test `rl-only` 3 seed (`baseline=question`, `kge=0`)

| Dataset | Subset | n | Hits@1 (mean ± std, %) | F1 (mean ± std, %) | ms/q |
|---|---|---:|---:|---:|---:|
| `pq-mix` | all | 711 | 90.34 ± 2.72 | 89.29 ± 2.99 | 4.41 |
| `pq-mix` | 2hop | 191 | 90.05 ± 5.00 | 88.52 ± 5.16 | 4.41 |
| `pq-mix` | 3hop | 520 | 90.45 ± 2.50 | 89.57 ± 2.74 | 4.41 |
| `pql-mix` | all | 264 | 88.76 ± 0.95 | 86.21 ± 2.20 | 4.32 |
| `pql-mix` | 2hop | 160 | 91.87 ± 1.09 | 88.51 ± 1.93 | 4.32 |
| `pql-mix` | 3hop | 104 | 83.98 ± 2.78 | 82.67 ± 3.37 | 4.32 |
| `metaqa-1hop` | all | 9,947 | 96.64 ± 0.19 | 97.82 ± 0.22 | 2.98 |
| `metaqa-2hop` | all | 14,872 | 87.38 ± 0.26 | 92.18 ± 0.07 | 3.21 |
| `metaqa-3hop` | all | 14,274 | 87.25 ± 0.56 | 88.93 ± 0.28 | 3.23 |

## 4. T3b & T4 — Số liệu cho Bảng 4 (MetaQA EN vs VI, 500 câu cùng ID)

### 4.1. Agent Zero-shot (`rl-only-vi`, 3 seed `metaqa-30k`) & Baseline `llm-only-vi`

| Method | Dataset | n | Hits@1 (%) | F1 (%) | ms/q |
|---|---|---:|---:|---:|---:|
| `rl-only-vi` (3 seed) | `metaqa-1hop-vi` | 500 | 87.73 ± 4.41 | 88.12 ± 5.27 | 4.37 |
| `rl-only-vi` (3 seed) | `metaqa-2hop-vi` | 500 | 44.07 ± 3.72 | 47.49 ± 4.16 | 4.52 |
| `rl-only-vi` (3 seed) | `metaqa-3hop-vi` | 500 | 37.13 ± 5.16 | 22.81 ± 2.97 | 4.69 |
| `llm-only-vi` (vLLM) | `metaqa-1hop-vi` | 500 | 10.60 | 7.98 | 66.30 |
| `llm-only-vi` (vLLM) | `metaqa-2hop-vi` | 500 | 6.80 | 5.75 | 58.80 |
| `llm-only-vi` (vLLM) | `metaqa-3hop-vi` | 500 | 17.20 | 8.57 | 42.90 |

### 4.2. LLM Planner EN vs VI (500 câu test cùng ID, `scripts/planner_stats.py`)

| Dataset | n | Valid (%) | Hop Match (%) | Exact Answer Set (%) | Answer Hit (%) | Answer F1 (%) | Mean Retries | Retry Rate (%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `metaqa-1hop` | 500 | 100.00 | 100.00 | 94.40 | 99.80 | 97.84 | 0.000 | 0.00 |
| `metaqa-1hop-vi` | 500 | 99.00 | 100.00 | 88.40 | 94.20 | 91.83 | 0.024 | 1.20 |
| `metaqa-2hop` | 500 | 100.00 | 100.00 | 59.40 | 98.60 | 93.11 | 0.032 | 3.00 |
| `metaqa-2hop-vi` | 500 | 99.40 | 100.00 | 59.00 | 94.20 | 88.73 | 0.052 | 4.20 |
| `metaqa-3hop` | 500 | 91.20 | 100.00 | 51.60 | 91.00 | 85.65 | 0.186 | 9.60 |
| `metaqa-3hop-vi` | 500 | 78.40 | 100.00 | 42.20 | 74.80 | 68.29 | 0.494 | 25.20 |

## 5. T5 — Soát tay chất lượng dịch MetaQA-vi (300 câu, `seed=42`)

| Tập | n | Đúng (%) | Sai nghĩa (%) | Sai tên thực thể (%) | Không tự nhiên (%) |
|---|---:|---:|---:|---:|---:|
| `metaqa-1hop` | 100 | 67 (67.0%) | 13 (13.0%) | 1 (1.0%) | 19 (19.0%) |
| `metaqa-2hop` | 100 | 68 (68.0%) | 10 (10.0%) | 0 (0.0%) | 22 (22.0%) |
| `metaqa-3hop` | 100 | 69 (69.0%) | 8 (8.0%) | 1 (1.0%) | 22 (22.0%) |
| **Tổng** | **300** | **204 (68.0%)** | **31 (10.3%)** | **2 (0.7%)** | **63 (21.0%)** |

## 6. T6 — Nháp Overleaf

- File LaTeX: `docs/overleaf_intro_problem_related.tex` + `docs/references_tung.bib` (nhúng `docs/fig1_problem.tex`).
