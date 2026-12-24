# LLM-guided KGQA

**Hỏi đáp nhiều bước trên đồ thị tri thức với sự dẫn đường của mô hình ngôn ngữ lớn**
*(Multi-Step Question Answering on Knowledge Graphs Guided by Large Language Models)*

LLM lập kế hoạch suy luận, còn agent học tăng cường (RL) đi trên đồ thị tri thức để tìm đáp án.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B-6E56CF)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ)
[![GPU](https://img.shields.io/badge/GPU-T4%2016GB-76B900?logo=nvidia&logoColor=white)](#lưu-ý-khi-chạy-trên-t4)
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
   - [Lưu ý khi chạy trên T4](#lưu-ý-khi-chạy-trên-t4)
5. [Hướng dẫn sử dụng](#hướng-dẫn-sử-dụng)
   - [Chuẩn bị dữ liệu](#1-chuẩn-bị-dữ-liệu)
   - [Baseline LLM-only và chạy thử trên T4](#2-baseline-llm-only-và-chạy-thử-trên-t4)
   - [Tách câu hỏi con bằng LLM](#3-tách-câu-hỏi-con-bằng-llm)
   - [Huấn luyện](#4-huấn-luyện)
   - [Đánh giá](#5-đánh-giá)
6. [Kết quả](#kết-quả)
7. [Lộ trình](#lộ-trình)
8. [Giấy phép](#giấy-phép)
9. [Ghi nhận](#ghi-nhận)
10. [Tài liệu tham khảo](#tài-liệu-tham-khảo)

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
              │     đi tới được thực thể, cos(sq, relation) ≥ τ;            │
              │     nếu không thì gửi lại lỗi để LLM sửa                    │
              └────────────────────────────┬────────────────────────────────┘
                                           │ reward theo từng hop + mục tiêu lookahead
                                           ▼
 thực thể chủ đề ───► agent RL đi trên KG từng hop ───► thực thể đáp án
                      • policy: LSTM lịch sử đường đi + attention câu hỏi theo relation
                      • LEGAT: graph attention với điểm "nhìn trước" (lookahead)
                      • reward cuối: 1 nếu đúng, ngược lại là điểm mềm từ ConvE
```

Phương pháp gồm bốn phần:

1. **Lập kế hoạch dần dần (progressive planning).** LLM tách mỗi câu hỏi train thành các câu hỏi con, mỗi câu ứng với một hop. Ở mỗi hop, agent được thưởng nếu relation nó chọn khớp với câu hỏi con tương ứng.
2. **Suy luận tăng cường (reinforced reasoning).** Agent được train bằng REINFORCE trên KG. Reward cuối dùng embedding ConvE để tín hiệu bớt thưa.
3. **Lookahead theo cấu trúc (LEGAT).** Policy chấm điểm mỗi hành động theo mức độ hứa hẹn của *các hop tiếp theo* từ đó. Nhờ vậy loại sớm những nhánh đúng cục bộ nhưng dẫn vào ngõ cụt.
4. **Không cần LLM khi suy luận.** LLM chỉ chạy một lần, offline, và kết quả được lưu lại. Lúc test chỉ chạy agent, nên rất nhanh.

### Khác biệt so với bài báo gốc

| | Bài báo PPRR | Project này |
|---|---|---|
| Planner | GPT-4 (API) | **Qwen2.5-7B-Instruct**, 4-bit, chạy local trên T4 |
| Encoder văn bản | BERT | **multilingual-e5-small** (đa ngôn ngữ, để thêm câu hỏi tiếng Việt sau; τ sẽ tune lại) |
| Planner | Chỉ tách câu hỏi con | Mỗi hop LLM **chọn relation** từ danh sách relation có thật trong KG ở hop đó, được biết số hop và có few-shot |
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

[⬆ Về đầu trang](#llm-guided-kgqa)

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

[⬆ Về đầu trang](#llm-guided-kgqa)

---

## Cấu trúc thư mục

```text
LLM-guided-KGQA/
├── configs/                    # mọi hyperparameter
│   ├── data/                   #   metaqa.yaml, pathquestion.yaml
│   ├── kge/                    #   conve.yaml
│   ├── planner/                #   qwen2.5-7b-awq.yaml  (backend auto|vllm|hf, τ, số lần thử lại)
│   └── agent/                  #   pprr.yaml, ablation_no_pp.yaml, ablation_no_legat.yaml
├── prompts/                    # decompose.txt, redecompose.txt, llm_only.txt
├── scripts/                    # các lệnh chạy (notebook gọi các script này)
│   ├── download_data.sh
│   ├── prepare_metaqa.py
│   ├── prepare_pathquestion.py
│   ├── run_planner.py          #   LLM tách câu hỏi con, lưu kết quả, chạy tiếp được nếu bị ngắt
│   ├── run_llm_only.py         #   baseline LLM-only + đo tốc độ/VRAM trên T4
│   ├── train_kge.py
│   ├── train_agent.py
│   └── evaluate.py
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
├── notebooks/                  # notebook "mỏng" cho Kaggle/Colab: 00_setup_env … 07_translate_vi
├── tests/                      # unit test chạy trên CPU
├── docs/                       # báo cáo, hình, đối chiếu bài báo ↔ code, related work
├── data/                       # (gitignore) raw/ và processed/
└── outputs/                    # (gitignore) checkpoint, log, prediction, kết quả planner
```

> **Nguyên tắc:** mọi logic nằm trong `src/`, notebook chỉ điều phối. Sửa code ở máy, push lên, rồi notebook tự `git pull` để dùng bản mới.

[⬆ Về đầu trang](#llm-guided-kgqa)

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
| `02_train_kge` | Pretrain ConvE |
| `03_llm_decomposition` | Chạy planner Qwen, lưu câu hỏi con, đo chất lượng tách câu hỏi |
| `04_train_agent` | Train agent RL (chạy tiếp được nếu bị ngắt) |
| `05_eval_ablation` | So sánh model đầy đủ với bản bỏ PP và bản bỏ LEGAT |
| `05_rl_only` | Train baseline RL-only, 3 seed × 3 dataset, chạy song song trên 2 GPU |
| `06_baselines_llm` | **Chạy thử trên T4**: chọn backend, đo VRAM và tốc độ; baseline LLM-only; ước lượng thời gian của planner |
| `07_translate_vi` | Dịch 500 câu test mỗi dataset sang tiếng Việt bằng Qwen, kiểm tra tự động |
| `09_rl_pp_conve` | `rl+pp` khởi tạo từ ConvE: train ConvE (100% triple), agent 3 seed × 3 dataset, chấm test, đóng gói zip |
| `10_pprr_full_conve` | Thêm LEGAT vào `rl+pp` + ConvE: MetaQA seed 0, PQ/PQL 3 seed, chấm test, so với notebook 09 |

### Lưu ý khi chạy trên T4

- **Độ chính xác số:** dùng fp16 ở mọi nơi, vì T4 không hỗ trợ bf16.
- **Bộ nhớ planner:** Qwen2.5-7B-AWQ cần khoảng 5.5 GB VRAM. Prompt chỉ liệt kê relation có thật quanh thực thể ở từng hop, nên dài tối đa khoảng 1.000 token (PQL); `max_model_len: 4096` là dư.
- **Backend:** mặc định là `auto`, tức thử vLLM trước và tự chuyển sang HF 4-bit (bitsandbytes) nếu vLLM không chạy được trên T4 (compute capability 7.5). Có thể ép bằng `--backend vllm` hoặc `--backend hf`.
- **Kaggle 2× T4:** thêm `--tp 2` để vLLM chia model ra hai GPU.

[⬆ Về đầu trang](#llm-guided-kgqa)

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
# ConvE (khởi tạo embedding + reward cuối mềm): --kge 1 (cần outputs/kge/<dataset>/conve.pt); mặc định tắt; rl_pp_conve.yaml và pprr_conve.yaml chỉ bật phần khởi tạo embedding
python scripts/train_agent.py --dataset pq-mix --seed 0 --kge 1
```

- `configs/kge/conve.yaml` có mục `datasets:` để đặt riêng cho từng dataset (PQ/PQL dùng batch 128, patience 40 vì KG nhỏ).
- `best.pt` được chọn theo **dev Hits@1**; mỗi lần train ghi một dòng `split=dev` vào `outputs/results.csv`.
- Chọn biến thể bằng `--config`: `configs/agent/pprr.yaml` (đầy đủ), `ablation_no_pp.yaml` (RL + LEGAT), `ablation_no_legat.yaml` (RL + PP), `rl_pp_conve.yaml` (RL + PP, khởi tạo từ ConvE), `pprr_conve.yaml` (đầy đủ, khởi tạo từ ConvE), `rl_only.yaml` (mặc định). `pprr` và `ablation_no_legat` cần `outputs/planner/<dataset>/subq_train.jsonl`.
- Chấm test từ checkpoint: `python scripts/eval_agent.py --ckpt outputs/agent/pq-mix/pprr-full/seed0/best.pt --dataset pq-mix --method pprr-full --seed 0`.

### Dịch câu hỏi sang tiếng Việt

```bash
python scripts/translate_vi.py --tp 2 --datasets metaqa-1hop metaqa-2hop metaqa-3hop
```

Kết quả ở `outputs/processed_vi/<dataset>-vi/` (`test.jsonl` + `kb.tsv`) và log từng câu ở `outputs/translate_vi/<dataset>/log.jsonl` (`ok`, `problems`). Câu không qua kiểm tra vẫn được ghi, có `ok=false`, để soát tay.

### 5. Đánh giá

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
- **Bảng kết quả:** mỗi lần chạy có ghi log sẽ thêm các dòng (tổng + từng hop) vào `outputs/results.csv`.

[⬆ Về đầu trang](#llm-guided-kgqa)

---

## Kết quả

> 🚧 Đang chạy thí nghiệm. Bảng sẽ được điền dần khi có kết quả.

Hits@1 (%) trên tập test:

| Phương pháp | MetaQA-3H | MetaQA-Mix | PQ-Mix | PQL-Mix |
|---|---|---|---|---|
| LLM-only, Qwen2.5-7B (không dùng KG; mẫu 500 câu, PQL đủ 264 câu) | 27.4 | – | 17.0 | 11.0 |
| Baseline RL (kiểu MultiHopKG) | – | – | – | – |
| Của ta, bỏ tách câu hỏi con (w/o PP) | – | – | – | – |
| Của ta, bỏ LEGAT | – | – | – | – |
| **Của ta (đầy đủ)** | – | – | – | – |
| *Bài báo PPRR (planner GPT-4), để tham khảo* | *99.5* | – | *96.9* | *98.1* |

LLM-only MetaQA 1-hop / 2-hop: 15.0 / 10.6. Hits@1 của MetaQA-3H bị thổi phồng vì mỗi câu có nhiều đáp án (F1 chỉ 13.9).

Baseline RL-only (reward 0/1, chưa dùng ConvE), **dev** Hits@1, trung bình ± độ lệch chuẩn 3 seed: PQ-Mix 86.5 ± 8.0, PQL-Mix 92.1 ± 1.9, MetaQA-Mix (metaqa-30k) 90.4 ± 0.4. Số test sẽ được điền vào bảng khi có.

Chất lượng planner trên PathQuestion được đo bằng tỉ lệ khớp hoàn toàn giữa chuỗi relation mà planner chọn và gold path, báo trong `notebooks/03_llm_decomposition.ipynb`. Phần tổng quan các phương pháp liên quan xem [`docs/related_work.md`](docs/related_work.md).

[⬆ Về đầu trang](#llm-guided-kgqa)

---

## Lộ trình

- [x] Khung project: config, script, notebook, test
- [x] Pipeline MetaQA và PathQuestion, đã kiểm tra số câu so với bản chính thức và gold path đi tới được đáp án
- [x] LLM planner: backend vLLM/HF, kiểm tra khớp KG, lưu kết quả chạy tiếp được (chưa chạy trên GPU)
- [x] Đánh giá: Hits@1, F1, tách theo số hop, bảng `results.csv` chung
- [x] Baseline LLM-only + notebook chạy thử trên T4 (`06_baselines_llm`)
- [x] Chạy thử trên T4 (Kaggle): backend, VRAM, giây/câu, điểm LLM-only
- [x] Planner chọn relation từ KG theo từng hop, có số hop và few-shot; encoder đa ngôn ngữ multilingual-e5-small
- [x] Chốt τ = 0: kiểm tra plan theo cấu trúc (số hop, relation có trong danh sách, đường đi tới được thực thể) thay cho cosine, vì cos của e5 không phân biệt được hop đúng/sai
- [x] Chạy planner cho toàn bộ tập train (PQ, PQL, MetaQA 90k câu theo template)
- [x] Pretrain ConvE cho 3 KG
- [x] Agent RL: môi trường, policy, REINFORCE, beam search; baseline RL-only 3 seed (dev)
- [x] Dịch 500 câu test MetaQA 1/2/3-hop sang tiếng Việt
- [ ] Agent: nạp ConvE, reward mềm, đánh giá test
- [x] Reward theo câu hỏi con (PP)
- [x] Mạng lookahead LEGAT và loss lookahead
- [ ] Baseline RL thuần và các ablation (w/o PP, w/o LEGAT)

[⬆ Về đầu trang](#llm-guided-kgqa)

---

## Giấy phép

Phát hành theo **giấy phép MIT**. Xem [`LICENSE`](LICENSE).

Các project bên thứ ba chỉ được dẫn link để tham khảo, không nằm trong repo này. Nếu sau này có sao chép hoặc chỉnh sửa sát code của họ (ví dụ MultiHopKG, BSD-3-Clause) thì phải giữ nguyên thông báo giấy phép gốc.

## Ghi nhận

- [salesforce/MultiHopKG](https://github.com/salesforce/MultiHopKG): tham khảo thiết kế cho suy luận đường đi bằng RL và reward shaping bằng ConvE
- [yuyuz/MetaQA](https://github.com/yuyuz/MetaQA), [zmtkeke/IRN](https://github.com/zmtkeke/IRN): dữ liệu
- Cấu trúc README dựa theo [Best-README-Template](https://github.com/othneildrew/Best-README-Template) và [mẫu research-code của Papers with Code](https://github.com/paperswithcode/releasing-research-code)

## Tài liệu tham khảo

```bibtex
@inproceedings{li2026pprr,
  title     = {Progressive Planning and Reinforced Reasoning: Large Language Model-Guided
               Multi-hop Question Answering over Knowledge Graph},
  author    = {Li, Xiang and Jiao, Runhai and Li, Ruifan and Wu, Dongnan and Qiao, Ruojiao and Liu, Lei},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  pages     = {22870--22884},
  year      = {2026}
}
```

- Lin et al., 2018. *Multi-Hop Knowledge Graph Reasoning with Reward Shaping.* EMNLP.
- Saxena et al., 2020. *Improving Multi-hop Question Answering over Knowledge Graphs using Knowledge Base Embeddings.* ACL.
- Zhang et al., 2018. *Variational Reasoning for Question Answering with Knowledge Graph.* AAAI. (MetaQA)
- Zhou et al., 2018. *An Interpretable Reasoning Network for Multi-Relation Question Answering.* COLING. (PathQuestion)
- Dettmers et al., 2018. *Convolutional 2D Knowledge Graph Embeddings.* AAAI. (ConvE)

[⬆ Về đầu trang](#llm-guided-kgqa)
