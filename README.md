# LM42 - LLM-guided KGQA

**Hỏi đáp nhiều bước trên đồ thị tri thức với sự dẫn đường của mô hình ngôn ngữ lớn**
*(Multi-Step Question Answering on Knowledge Graphs Guided by Large Language Models)*

LLM lập kế hoạch suy luận, còn agent học tăng cường (RL) đi trên đồ thị tri thức để tìm đáp án.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B-6E56CF)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ)
[![GPU](https://img.shields.io/badge/GPU-T4%2016GB-76B900?logo=nvidia&logoColor=white)](#yêu-cầu)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[Báo lỗi](https://github.com/Khang206206/LLM-guided-KGQA/issues) · [Đề xuất tính năng](https://github.com/Khang206206/LLM-guided-KGQA/issues)

## Mục lục

1. [Giới thiệu](#giới-thiệu)
   - [Phương pháp](#phương-pháp)
   - [Khác biệt so với bài báo gốc](#khác-biệt-so-với-bài-báo-gốc)
   - [Công nghệ sử dụng](#công-nghệ-sử-dụng)
2. [Dữ liệu](#dữ-liệu)
3. [Cấu trúc thư mục](#cấu-trúc-thư-mục)
4. [Bắt đầu](#bắt-đầu)
   - [Yêu cầu](#yêu-cầu)
   - [Cài đặt](#cài-đặt)
   - [Chạy trên Kaggle / Colab](#chạy-trên-kaggle--colab)
5. [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
   - [Chuẩn bị dữ liệu](#1-chuẩn-bị-dữ-liệu)
   - [Baseline LLM-only và chạy thử trên T4](#2-baseline-llm-only-và-chạy-thử-trên-t4)
   - [Tách câu hỏi con bằng LLM](#3-tách-câu-hỏi-con-bằng-llm)
   - [Huấn luyện](#4-huấn-luyện)
   - [Câu hỏi tiếng Việt](#5-câu-hỏi-tiếng-việt)
   - [Đánh giá](#6-đánh-giá)
6. [Kết quả](#kết-quả)
   - [Tái lập kết quả](#tái-lập-kết-quả)
   - [Notebook trên Kaggle](#notebook-trên-kaggle)
7. [Thành viên](#thành-viên)

---

## Giới thiệu

**Hỏi đáp trên đồ thị tri thức (Knowledge Graph Question Answering, KGQA)** trả lời câu hỏi bằng ngôn ngữ tự nhiên dựa trên các sự kiện trong đồ thị tri thức (KG). Với câu hỏi **nhiều bước (multi-hop)**, đáp án cách thực thể được nhắc trong câu hỏi nhiều cạnh:

> *"Các bộ phim có chung diễn viên với **Killing Me Softly** được phát hành bằng ngôn ngữ nào?"*
>
> `Killing Me Softly` —starred_actors→ `diễn viên` —starred_actors⁻¹→ `phim` —in_language→ **`ngôn ngữ`**

Agent học tăng cường có thể tìm ra những đường đi như vậy, và đường đi đó dễ diễn giải. Tuy nhiên agent dò đường một cách mù quáng, vì tín hiệu duy nhất nó nhận được là có tới đúng đáp án ở bước cuối hay không. Project này dùng **LLM làm người lập kế hoạch** để hướng dẫn agent theo từng bước.

### Phương pháp

Thiết kế dựa trên **PPRR** ([Li et al., Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1147.pdf)). Tác giả không công bố code, nên đây là bản cài đặt độc lập, được điều chỉnh để chạy trên một GPU T4.

```
              ┌─────────────────────── chỉ lúc train ───────────────────────┐
  câu hỏi ───►│ LLM planner (Qwen2.5-7B)                                    │
              │   → mỗi hop: 1 relation chọn từ KG + 1 câu hỏi con          │
              │   → kiểm tra khớp KG: đúng số hop, relation có thật, đường  │
              │     đi tới được thực thể, cos(sq, relation) ≥ τ (τ = 0);    │
              │     nếu không thì gửi lại lỗi để LLM sửa                    │
              └────────────────────────────┬────────────────────────────────┘
                                           │ reward theo từng hop + khởi tạo ConvE
                                           ▼
 thực thể chủ đề ───► agent RL đi trên KG từng hop ───► thực thể đáp án
                      • policy: LSTM lịch sử đường đi + attention câu hỏi theo relation
                      • embedding thực thể và relation khởi tạo từ ConvE
                      • reward cuối: 1 nếu đúng, 0 nếu sai
```

Phương pháp gồm bốn phần:

1. **Lập kế hoạch dần dần (progressive planning).** Với mỗi câu hỏi train, LLM chọn một relation có thật trong KG và viết một câu hỏi con cho từng hop. Reward ở mỗi hop là độ tương đồng cosine giữa relation agent đi và relation trong kế hoạch, trừ đi cosine trung bình của relation trong kế hoạch với mọi relation. Câu hỏi không có kế hoạch hợp lệ chỉ nhận reward cuối. Câu hỏi con chỉ dùng để train LEGAT.
2. **Suy luận tăng cường (reinforced reasoning).** Agent được train bằng REINFORCE trên KG, với reward cuối là 1 nếu dừng ở đáp án đúng và 0 nếu sai. Embedding thực thể và relation được khởi tạo từ ConvE train trên toàn bộ triple của KG.
3. **Lookahead theo cấu trúc (LEGAT), chỉ dùng trong ablation.** Policy chấm điểm mỗi hành động theo mức độ hứa hẹn của *các hop tiếp theo* từ đó. LEGAT không cải thiện kết quả nên không nằm trong mô hình chính.
4. **Không cần LLM khi suy luận.** LLM chỉ chạy một lần, offline, và kết quả được lưu lại. Lúc test chỉ chạy agent, nên rất nhanh.

### Khác biệt so với bài báo gốc

| | Bài báo PPRR | Project này |
|---|---|---|
| Planner | GPT-4 (API) | **Qwen2.5-7B-Instruct**, 4-bit, chạy local trên T4 |
| Encoder văn bản | BERT | **multilingual-e5-small** (đa ngôn ngữ, dùng được cho câu hỏi tiếng Việt; τ = 0, kế hoạch được kiểm tra theo cấu trúc) |
| Cách lập kế hoạch | Chỉ tách câu hỏi con | Mỗi hop LLM **chọn relation** từ danh sách relation có thật trong KG ở hop đó, được biết số hop và có few-shot |
| Reward theo hop | So với relation suy ra từ câu hỏi con | So với **relation planner chọn**, trừ cosine trung bình |
| LEGAT | Có trong mô hình chính | Chỉ dùng trong ablation |
| Dataset | WebQSP, PQ, PQL, MetaQA | **MetaQA, PQ, PQL** |
| Phần cứng | 2× NVIDIA A40 | 2× T4 (Kaggle) / 1× T4 16 GB (Colab) |

### Công nghệ sử dụng

| Thành phần | Công cụ |
|---|---|
| Nền tảng | Python ≥ 3.10, PyTorch (fp16, vì T4 không hỗ trợ bf16) |
| LLM planner | [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) qua [vLLM](https://github.com/vllm-project/vllm); dự phòng: 🤗 Transformers + bitsandbytes 4-bit |
| Encoder văn bản | [sentence-transformers](https://www.sbert.net/) · [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) |
| Embedding KG | ConvE (tự cài đặt, thiết kế theo [MultiHopKG](https://github.com/salesforce/MultiHopKG)) |
| RL | REINFORCE với action dropout |
| Cấu hình | YAML có kế thừa (`base:`) và biến `${var}` |
| Môi trường chạy | Kaggle Notebooks (ưu tiên) / Google Colab |
| Kiểm thử | pytest |

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Dữ liệu

| Dataset | KG | Train / Dev / Test | Nguồn |
|---|---|---|---|
| **MetaQA** 1-hop | WikiMovies: 43k thực thể, 9 relation, 134k triple | 96.106 / 9.992 / 9.947 | [yuyuz/MetaQA](https://github.com/yuyuz/MetaQA)¹ |
| **MetaQA** 2-hop | như trên | 118.980 / 14.872 / 14.872 | 〃 |
| **MetaQA** 3-hop | như trên | 114.196 / 14.274 / 14.274 | 〃 |
| **PQ** (PathQuestion) 2H + 3H | Tập con Freebase: 13 relation | 5.684 / 711 / 711 | [zmtkeke/IRN](https://github.com/zmtkeke/IRN) |
| **PQL** (PathQuestion-Large) 2H + 3H | Tập con Freebase: 411 relation | 2.099 / 262 / 264 | [zmtkeke/IRN](https://github.com/zmtkeke/IRN) |

¹ Tải từ bản mirror trên Hugging Face [`camazlucas/MetaQA`](https://huggingface.co/datasets/camazlucas/MetaQA), vì thư mục Google Drive chính thức không tải tự động bằng script được. `prepare_metaqa.py` tự đối chiếu số câu train/dev/test với số liệu chính thức ở trên.

- **Chia tập PathQuestion.** PathQuestion không có split chính thức, nên được chia ngẫu nhiên 8 : 1 : 1 (seed 42), giống IRN.
- **Gold path.** PathQuestion có sẵn chuỗi relation đúng cho mỗi câu. Ta dùng nó để đo chất lượng tách câu hỏi con của planner.
- **Các tập con đã xử lý:** `metaqa-{1,2,3}hop`, `metaqa-mix`, `pq-{2h,3h,mix}`, `pql-{2h,3h,mix}`.

Mọi tập con được chuyển về cùng một định dạng trong `data/processed/<subset>/`:

```text
kb.tsv                   head \t relation \t tail     (cạnh ngược r_inv được thêm khi nạp)
{train,dev,test}.jsonl   {"id", "question", "topic_entity", "answers": [...], "hops", "gold_path": [...] | null}
```

Kết quả của planner được lưu riêng trong `outputs/planner/<subset>/subq_train.jsonl` (câu hỏi con, relation khớp, điểm cosine).

Dữ liệu không được commit lên git. Chi tiết xem [`data/README.md`](data/README.md).

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Cấu trúc thư mục

```text
LLM-guided-KGQA/
├── configs/                    # mọi hyperparameter
│   ├── data/                   #   metaqa.yaml, pathquestion.yaml
│   ├── kge/                    #   conve.yaml
│   ├── planner/                #   qwen2.5-7b-awq.yaml  (backend auto|vllm|hf, τ, số lần thử lại)
│   └── agent/                  #   rl_only, rl_only_conve (RL-only + ConvE), rl_pp_conve (mô hình chính), pprr_conve (thêm LEGAT), …
├── prompts/                    # decompose, redecompose, llm_only, translate_vi; fewshot/
├── scripts/                    # các lệnh chạy (notebook gọi các script này)
│   ├── download_data.sh
│   ├── prepare_metaqa.py
│   ├── prepare_pathquestion.py
│   ├── sample_metaqa.py        #   lấy mẫu metaqa-30k
│   ├── data_stats.py           #   bảng thống kê dữ liệu
│   ├── translate_vi.py         #   dịch câu hỏi test sang tiếng Việt
│   ├── run_planner.py          #   LLM tách câu hỏi con, lưu kết quả, chạy tiếp được nếu bị ngắt
│   ├── run_llm_only.py         #   baseline LLM-only + đo tốc độ/VRAM trên T4
│   ├── train_kge.py
│   ├── train_agent.py
│   ├── eval_agent.py           #   chấm checkpoint của agent trên tập test
│   ├── planner_stats.py        #   chất lượng planner, so sánh tiếng Anh và tiếng Việt
│   ├── evaluate.py             #   chấm một file prediction
│   └── score_without_duplicates.py  # chấm lại test khi bỏ câu trùng hoặc đường đi đã có trong tập train
├── src/kgqa/                   # package Python chính
│   ├── config.py               #   nạp YAML
│   ├── metrics.py              #   Hits@1, F1, tách theo số hop
│   ├── results.py              #   ghi điểm vào outputs/results.csv
│   ├── data/                   #   KnowledgeGraph, QAExample
│   ├── planner/                #   backend LLM, đọc câu trả lời, kiểm tra khớp KG
│   ├── encoders/               #   sentence encoder có cache
│   ├── kge/                    #   ConvE
│   ├── agent/                  #   môi trường, policy, LEGAT, reward
│   ├── baselines/              #   LLM-only
│   └── utils/                  #   đường dẫn, seed, thông tin GPU
├── notebooks/                  # notebook "mỏng" cho Kaggle/Colab: 00_setup_env … 11_rl_only_conve
├── tests/                      # unit test chạy trên CPU
├── docs/                       # thiết kế agent, kết quả chi tiết, đối chiếu bài báo ↔ code, related work
├── data/                       # (gitignore) raw/ và processed/
└── outputs/                    # (gitignore) checkpoint, log, prediction, kết quả planner
```

> **Nguyên tắc:** mọi logic nằm trong `src/`, notebook chỉ điều phối. Sửa code ở máy, push lên, rồi notebook tự `git pull` để dùng bản mới.

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Bắt đầu

### Yêu cầu

- Python ≥ 3.10
- GPU CUDA để chạy planner và train. Một **NVIDIA T4 (16 GB)** là đủ.

### Cài đặt

```bash
git clone https://github.com/Khang206206/LLM-guided-KGQA.git
cd LLM-guided-KGQA

pip install -e ".[dev]"        # phần lõi + pytest
pip install -e ".[llm]"        # backend planner Transformers/bitsandbytes
pip install vllm               # tùy chọn: backend planner nhanh hơn (cần kiểm tra hỗ trợ T4)

python -m pytest -q            # kiểm tra nhanh (CPU)
```

### Chạy trên Kaggle / Colab

**Kaggle (khuyến nghị):** có 2× T4, khoảng 30 giờ GPU mỗi tuần, và chế độ *Save & Run All* chạy ngầm tối đa 12 giờ.

1. Chọn **New Notebook → File → Import Notebook → GitHub** → repo này → chọn notebook cần chạy.
2. Trong **Settings**, chọn **Accelerator: GPU T4 x2** và bật **Internet: On** (tài khoản cần xác minh số điện thoại).
3. Bấm **Save Version → Save & Run All** để chạy ngầm. Kết quả nằm trong `/kaggle/working/outputs/`.

Cell đầu tiên của mỗi notebook tự làm các việc sau:

- clone hoặc pull repo, rồi chạy `pip install -e .`;
- dựng lại dữ liệu đã xử lý nếu chưa có (mất khoảng 1–2 phút);
- đặt `KGQA_OUTPUT_DIR` vào `/kaggle/working/outputs` (Kaggle) hoặc Google Drive (Colab);
- trên Kaggle: nếu output của một version trước được gắn làm input, thư mục `outputs/` cũ sẽ được chép lại để chạy tiếp.

| Notebook | Mục đích |
|---|---|
| `00_setup_env` | Thiết lập môi trường + chạy unit test |
| `01_data_exploration` | Tải, xử lý và khám phá dữ liệu |
| `02_train_kge` | Pretrain ConvE trên 90% triple để đo link prediction |
| `03_llm_decomposition` | Chạy planner Qwen, lưu câu hỏi con, đo chất lượng tách câu hỏi |
| `04_train_agent` | Train một cấu hình trên một tập để chạy thử, mặc định RL-only trên PQ |
| `05_rl_without_conve` | Train RL-only và `rl+pp` (không ConvE), 3 seed × 3 dataset, chạy song song trên 2 GPU; chọn bằng `RUN_METHODS` |
| `06_baselines_llm` | **Chạy thử trên T4**: chọn backend, đo VRAM và tốc độ; baseline LLM-only; ước lượng thời gian của planner |
| `07_translate_vi` | Dịch 500 câu test mỗi dataset sang tiếng Việt bằng Qwen, kiểm tra tự động |
| `08_eval_test_vi` | Chấm test RL-only 3 seed; chấm LLM-only, RL-only và planner trên câu hỏi tiếng Việt |
| `09_rl_pp_conve` | **Mô hình chính**: `rl+pp` khởi tạo từ ConvE: train ConvE (100% triple), agent 3 seed × 3 dataset, chấm test, đóng gói zip |
| `10_pprr_full_conve` | Thêm LEGAT vào `rl+pp` + ConvE: 3 seed × 3 tập, chấm test, so với notebook 09 |
| `11_rl_only_conve` | RL-only khởi tạo từ ConvE, không có reward theo hop: 3 seed × 3 tập, chấm test tiếng Anh và tiếng Việt, so với notebook 09 |

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Hướng dẫn sử dụng

Mọi script đọc hai biến môi trường `KGQA_DATA_DIR` và `KGQA_OUTPUT_DIR`, mặc định là `./data` và `./outputs`.

### 1. Chuẩn bị dữ liệu

```bash
bash scripts/download_data.sh all        # hoặc: pathquestion | metaqa
python scripts/prepare_pathquestion.py
python scripts/prepare_metaqa.py
python scripts/sample_metaqa.py          # metaqa-30k: 30k câu train mỗi hop, lấy mẫu theo template, seed 42
python scripts/data_stats.py             # bảng thống kê dữ liệu -> outputs/stats/
```

### 2. Baseline LLM-only và chạy thử trên T4

```bash
# nạp LLM một lần; 500 câu test ngẫu nhiên mỗi dataset; ghi Hits@1/F1 + giây/câu + VRAM
python scripts/run_llm_only.py --backend auto --sample 500 \
    --datasets pq-mix pql-mix metaqa-1hop metaqa-2hop metaqa-3hop
```

### 3. Tách câu hỏi con bằng LLM

```bash
# chạy thử 64 câu trước: in ra giây/câu và thời gian ước lượng cho toàn bộ tập
python scripts/run_planner.py --dataset pq-mix --split train --limit 64
# chạy đầy đủ (chạy tiếp được: các câu đã xử lý sẽ được bỏ qua)
python scripts/run_planner.py --dataset pq-mix --split train
# MetaQA: tách theo template, 5 câu đại diện mỗi template, dùng chung kế hoạch cho cả template
python scripts/run_planner.py --dataset metaqa-30k --split train --per-template 5
```

Cả hai script nhận `--backend auto|vllm|hf` và `--tp N` để ghi đè config.

Mỗi câu hỏi, LLM nhận số hop (chỉ dùng lúc train), vài ví dụ mẫu trong `prompts/fewshot/<metaqa|pq|pql>.txt` và danh sách relation có thật ở từng hop, rồi trả về một relation và một câu hỏi con cho mỗi hop. Kế hoạch sai (sai số hop, relation không có trong danh sách, đường đi không tới thực thể nào, hoặc cos < τ) được gửi lại kèm lỗi, tối đa `max_retries` lần. Mỗi dòng kết quả có thêm `valid` và `problems`.

### 4. Huấn luyện

```bash
# ConvE -> outputs/kge/<dataset>/conve.pt + metrics.json; bỏ qua dataset đã có metrics.json, chạy tiếp từ conve.pt
python scripts/train_kge.py --dataset pq-mix
# ConvE trên toàn bộ triple (để khởi tạo embedding cho agent, không có điểm link prediction) -> conve-all-triples.pt
python scripts/train_kge.py --dataset pq-mix --all-triples
python scripts/train_agent.py --config configs/agent/rl_pp_conve.yaml --dataset pq-mix --seed 0
# baseline RL-only (reward 0/1) -> outputs/agent/<dataset>/rl-only/seed<k>/{last,best}.pt
python scripts/train_agent.py --dataset pq-mix --seed 0
python scripts/train_agent.py --dataset pq-mix --steps 10 --seed 0   # chạy thử
# ConvE (khởi tạo embedding + reward cuối mềm): --kge 1 (cần outputs/kge/<dataset>/conve.pt); mặc định tắt; rl_only_conve.yaml, rl_pp_conve.yaml và pprr_conve.yaml chỉ bật phần khởi tạo embedding
python scripts/train_agent.py --dataset pq-mix --seed 0 --kge 1
```

- `configs/kge/conve.yaml` có mục `datasets:` để đặt riêng cho từng dataset (PQ/PQL dùng batch 128, patience 40 vì KG nhỏ).
- `best.pt` được chọn theo **dev Hits@1**; mỗi lần train ghi một dòng `split=dev` vào `outputs/results.csv`.
- Chọn biến thể bằng `--config`: `configs/agent/pprr.yaml` (đầy đủ), `ablation_no_pp.yaml` (RL + LEGAT), `ablation_no_legat.yaml` (RL + PP), `rl_pp_conve.yaml` (RL + PP, khởi tạo từ ConvE), `pprr_conve.yaml` (đầy đủ, khởi tạo từ ConvE), `rl_only_conve.yaml` (RL-only, khởi tạo từ ConvE), `rl_only.yaml` (mặc định). Mọi biến thể có PP (tất cả trừ `rl_only`, `rl_only_conve` và `ablation_no_pp`) cần `outputs/planner/<dataset>/subq_train.jsonl`.
- Chấm test từ checkpoint: `python scripts/eval_agent.py --ckpt outputs/agent/pq-mix/rl+pp+conve/seed0/best.pt --dataset pq-mix --method rl+pp+conve --seed 0`.

### 5. Câu hỏi tiếng Việt

```bash
python scripts/translate_vi.py --tp 2 --datasets metaqa-1hop metaqa-2hop metaqa-3hop
```

Kết quả ở `data/processed/<dataset>-vi/` (`test.jsonl` + `kb.tsv`) và log từng câu ở `outputs/translate_vi/<dataset>/log.jsonl` (`ok`, `problems`). Câu không qua kiểm tra vẫn được ghi, có `ok=false`, để soát tay.

Bảng kết quả dùng bản dịch đã được sửa sau khi soát, có trong `translate_vi/metaqa-vi-translate.zip` trên [Google Drive](#tái-lập-kết-quả). Giải nén tại thư mục gốc của repo; `eval_agent.py` tự tìm dữ liệu trong `outputs/processed_vi/`.

Chấm mô hình chính trên câu hỏi tiếng Việt (agent chỉ train bằng tiếng Anh, KG giữ nguyên):

```bash
for seed in 0 1 2; do
  for hop in 1 2 3; do
    python scripts/eval_agent.py \
      --ckpt outputs/agent/metaqa-30k/rl+pp+conve/seed$seed/best.pt \
      --dataset metaqa-${hop}hop-vi --method rl+pp+conve-vi --seed $seed
  done
done
```

### 6. Đánh giá

```bash
python scripts/evaluate.py --dataset pq-mix --split test \
  --predictions outputs/llm_only/pq-mix/predictions.jsonl \
  --only-predicted \
  --method llm-only            # tùy chọn: ghi điểm vào outputs/results.csv
```

- **Định dạng prediction:** mỗi dòng một đối tượng JSON, `{"id": "...", "ranked": ["entity", ...], "predicted": ["entity", ...]}`.
  - `ranked` dùng để tính **Hits@1**.
  - `predicted` là tập đáp án dùng để tính **F1**; không bắt buộc, mặc định lấy entity đứng đầu.
- **So khớp tên:** tên entity được chuẩn hóa trước khi so khớp (chữ hoa/thường, `_` hay dấu cách, dấu câu), nên câu trả lời tự do của LLM vẫn chấm được với tên trong KG.
- **Tách theo số hop:** điểm được báo riêng cho từng số hop.
- **`--only-predicted`:** chỉ chấm các câu có dự đoán. Dùng khi chạy trên mẫu; nếu không, câu thiếu dự đoán bị tính là sai.
- **Câu trùng giữa train và test:** `python scripts/score_without_duplicates.py --dataset pql-mix` chấm lại các dự đoán đã có sau khi bỏ câu test trùng với tập train, và trên các câu có đường đi chưa gặp khi train; kết quả ở [docs/results.md](docs/results.md#pql-khi-bỏ-câu-test-trùng-với-tập-train).
- **Bảng kết quả:** mỗi lần chạy có ghi log sẽ thêm các dòng (tổng + từng hop) vào `outputs/results.csv`.

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Kết quả

Hits@1 (%) trên tập test, trung bình ± độ lệch chuẩn của 3 seed:

| Phương pháp | PQ | PQL | MetaQA 1-hop | MetaQA 2-hop | MetaQA 3-hop |
|---|---|---|---|---|---|
| LLM-only (Qwen2.5-7B, không dùng KG)¹ | 17.00 | 10.98 | 15.00 | 10.60 | 27.40 |
| RL-only | 90.34 ± 2.72 | 88.76 ± 0.95 | 96.65 ± 0.19 | 87.38 ± 0.26 | 87.25 ± 0.55 |
| RL-only, khởi tạo ConvE | 91.65 ± 1.55 | 91.79 ± 0.44 | 96.59 ± 0.29 | 89.42 ± 0.39 | 89.29 ± 0.12 |
| **RL+PP, khởi tạo ConvE (mô hình chính)** | **92.17 ± 0.57** | 91.92 ± 1.09 | 96.77 ± 0.18 | **89.94 ± 0.15** | **89.30 ± 0.47** |
| Ablation: bỏ ConvE | 90.58 ± 1.43 | **92.05 ± 0.66** | **96.84 ± 0.08** | 88.02 ± 0.05 | 87.36 ± 0.41 |
| Ablation: thêm LEGAT | 92.12 ± 1.46 | 90.66 ± 0.79 | 96.43 ± 0.56 | 89.78 ± 0.02 | 89.02 ± 0.42 |

¹ Một lần chạy trên mẫu 500 câu mỗi tập; PQL dùng đủ 264 câu.

Riêng ConvE đã mang lại phần lớn mức tăng Hits@1 so với RL-only. Khi cả hai agent đều khởi tạo từ ConvE, reward theo hop chỉ tăng Hits@1 rõ ở MetaQA 2-hop (+0.52), nhưng tăng F1 ở PQL (+1.64), MetaQA 2-hop (+0.96) và 3-hop (+2.03).

Hits@1 (%) trên cùng 500 câu MetaQA mỗi hop, câu hỏi tiếng Anh (EN) và bản dịch tiếng Việt (VI):

| Phương pháp | 1-hop EN | 1-hop VI | 2-hop EN | 2-hop VI | 3-hop EN | 3-hop VI |
|---|---|---|---|---|---|---|
| LLM-only | 15.0 | 10.8 | 10.6 | 7.6 | 27.4 | 17.0 |
| RL-only | 97.00 ± 0.40 | 89.40 ± 5.30 | 86.47 ± 2.37 | 45.60 ± 1.39 | 87.93 ± 0.50 | 38.87 ± 4.15 |
| **RL+PP, khởi tạo ConvE** | 96.80 ± 0.00 | **94.07 ± 0.42** | **91.13 ± 0.31** | **64.60 ± 1.06** | **89.27 ± 1.10** | **49.40 ± 7.69** |

F1, kết quả theo số hop và chất lượng planner: [`docs/results.md`](docs/results.md). Tổng quan các phương pháp liên quan: [`docs/related_work.md`](docs/related_work.md).

### Tái lập kết quả

Checkpoint, kế hoạch của planner, bản dịch tiếng Việt và file dự đoán nằm trên [Google Drive](https://drive.google.com/drive/folders/1v48gRpk9Z00KORYUE9dHW_WAvWZhM1x_). Mỗi file zip chứa sẵn thư mục `outputs/`, nên chỉ cần giải nén tại thư mục gốc của repo, hoặc gắn làm input của notebook trên Kaggle.

| Kết quả | Notebook | Input cần có |
|---|---|---|
| Kế hoạch của planner | `03_llm_decomposition` | – |
| LLM-only | `06_baselines_llm` | – |
| RL-only, bỏ ConvE (train) | `05_rl_without_conve` | `planner-subq-train.zip` |
| RL-only (test), bảng tiếng Việt của LLM-only và RL-only | `08_eval_test_vi` | `agent-rl-only-3seed.zip`, `metaqa-vi-translate.zip` |
| RL+PP khởi tạo ConvE, bỏ ConvE (test) | `09_rl_pp_conve` | `planner-subq-train.zip`, `agent-rl-pp-3seed.zip` |
| Thêm LEGAT | `10_pprr_full_conve` | `planner-subq-train.zip`, `conve-all-triples.zip`, `agent-rl-pp-conve-3seed.zip` |
| RL-only khởi tạo ConvE (tiếng Anh và tiếng Việt) | `11_rl_only_conve` | `conve-all-triples.zip`, `metaqa-vi-translate.zip`, `agent-rl-pp-conve-3seed.zip` |
| RL+PP trên tiếng Việt | lệnh ở mục [Câu hỏi tiếng Việt](#5-câu-hỏi-tiếng-việt) | `agent-rl-pp-conve-3seed.zip`, `metaqa-vi-translate.zip` |

Train trên GPU không tất định hoàn toàn, nên chạy lại cùng seed có thể cho số hơi khác.

### Notebook trên Kaggle

Các lần chạy cho ra kết quả ở trên, kèm log:

| Nội dung | Link Kaggle | Notebook trong repo |
|---|---|---|
| LLM planner | [PQ và PQL (version 4)](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-llm-planner?scriptVersionId=379382704), [MetaQA-30k (version 5)](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-llm-planner?scriptVersionId=379621469) | `03_llm_decomposition` |
| LLM-only trên câu hỏi tiếng Anh | [version 1](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-llm-only-baseline?scriptVersionId=378296052) | `06_baselines_llm` |
| Train agent không dùng ConvE | [RL-only (version 5)](https://www.kaggle.com/code/nganguyen1978/kgqa-rl-agents-without-conve?scriptVersionId=384486977), [RL+PP (version 9)](https://www.kaggle.com/code/nganguyen1978/kgqa-rl-agents-without-conve?scriptVersionId=385290185) | `05_rl_without_conve` |
| RL+PP khởi tạo ConvE (mô hình chính) | [version 1](https://www.kaggle.com/code/nganguyen1978/kgqa-rl-pp-with-conve-main?scriptVersionId=387447216) | `09_rl_pp_conve` |
| Thêm LEGAT vào mô hình chính | [version 2](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-rl-pp-with-conve-and-legat?scriptVersionId=387857403) | `10_pprr_full_conve` |
| RL-only khởi tạo ConvE | [version 1](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-rl-only-with-conve?scriptVersionId=390586247) | `11_rl_only_conve` |
| Bản dịch tiếng Việt ban đầu | [version 1](https://www.kaggle.com/code/phchatrn/kgqa-vietnamese-translation?scriptVersionId=382638021) | `07_translate_vi` |
| Chấm test RL-only và câu hỏi tiếng Việt | [version 1](https://www.kaggle.com/code/minhkhangtrnphc/kgqa-rl-only-and-vietnamese-tests?scriptVersionId=387492765) | `08_eval_test_vi` |

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)

---

## Thành viên

| Họ tên | MSSV |
|---|---|
| Trần Phước Minh Khang | 24122036 |
| Ngô Thanh Tùng | 24122056 |

[⬆ Về đầu trang](#lm42---llm-guided-kgqa)
