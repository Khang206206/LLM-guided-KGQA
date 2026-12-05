# LLM-guided KGQA

**Multi-Step Question Answering on Knowledge Graphs Guided by Large Language Models**

An LLM plans the reasoning and an RL agent walks the knowledge graph.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5--7B-6E56CF)](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ)
[![GPU](https://img.shields.io/badge/GPU-T4%2016GB-76B900?logo=nvidia&logoColor=white)](#t4-notes)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Khang206206/LLM-guided-KGQA/blob/main/notebooks/00_setup_env.ipynb)

[Report a bug](https://github.com/Khang206206/LLM-guided-KGQA/issues) · [Request a feature](https://github.com/Khang206206/LLM-guided-KGQA/issues)

## Table of Contents

1. [About the Project](#about-the-project)
   - [Method](#method)
   - [Differences from the Reference Paper](#differences-from-the-reference-paper)
   - [Built With](#built-with)
2. [Datasets](#datasets)
3. [Project Structure](#project-structure)
4. [Getting Started](#getting-started)
   - [Prerequisites](#prerequisites)
   - [Installation](#installation)
   - [Running on Colab / Kaggle](#running-on-colab--kaggle)
   - [T4 Notes](#t4-notes)
5. [Usage](#usage)
   - [Data Preparation](#1-data-preparation)
   - [LLM-only Baseline and T4 Smoke Test](#2-llm-only-baseline-and-t4-smoke-test)
   - [LLM Planning](#3-llm-planning-sub-question-decomposition)
   - [Training](#4-training)
   - [Evaluation](#5-evaluation)
6. [Results](#results)
7. [Roadmap](#roadmap)
8. [License](#license)
9. [Acknowledgments](#acknowledgments)
10. [References](#references)


---

## About the Project

**Knowledge Graph Question Answering (KGQA)** answers a natural-language question by reasoning over the facts in a knowledge graph. In the **multi-hop** setting, the answer is several edges away from the entity mentioned in the question:

> *"What languages are the films that share actors with **Killing Me Softly** in?"*
>
> `Killing Me Softly` —starred_actors→ `actor` —starred_actors⁻¹→ `film` —in_language→ **`language`**

Reinforcement-learning agents can find these paths, and the paths they find are easy to interpret. However, they explore blindly, because the only feedback they get is whether they reached the right answer at the end. This project uses an **LLM as a planner** to give the agent step-by-step guidance.

### Method

The design follows **PPRR** ([Li et al., Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1147.pdf)). The authors did not release code, so this is an independent implementation, adapted to fit a single T4 GPU.

```
              ┌───────────────────── training only ─────────────────────┐
 question ───►│ LLM planner (Qwen2.5-7B)                                │
              │   → ordered sub-questions  sq1, sq2, sq3                │
              │   → KG-alignment check: each sq must match a relation   │
              │     (cos ≥ τ), otherwise re-prompt                      │
              └──────────────────────────┬──────────────────────────────┘
                                         │ per-hop reward + lookahead targets
                                         ▼
 topic entity ───► RL agent walks the KG hop by hop ───► answer entity
                   • policy: LSTM path history + relation-aware question attention
                   • LEGAT: graph attention with lookahead value scores
                   • terminal reward: 1 if correct, else ConvE soft score
```

The method has four parts:

1. **Progressive planning.** The LLM decomposes each training question into sub-questions, one per hop. At each hop, the agent is rewarded when the relation it chooses matches the current sub-question.
2. **Reinforced reasoning.** The agent is trained with REINFORCE on the KG. The final reward uses ConvE embeddings, which makes the reward signal less sparse.
3. **Structure-aware lookahead (LEGAT).** The policy scores each candidate action by how good the *following* hops look from there. This prunes paths that look right locally but lead to dead ends.
4. **No LLM at inference time.** The LLM runs once, offline, and its output is cached. At test time only the agent runs, so inference is fast.

### Differences from the Reference Paper

| | PPRR paper | This project |
|---|---|---|
| Planner | GPT-4 (API) | **Qwen2.5-7B-Instruct**, 4-bit, local on a T4 |
| Text encoder | BERT | **bge-small-en-v1.5** (τ = 0.6 kept for now; to be re-tuned) |
| Benchmarks | WebQSP, PQ, PQL, MetaQA | **MetaQA, PQ, PQL** (WebQSP planned) |
| Hardware | 2× NVIDIA A40 | 1× T4 16 GB (Colab) / 2× T4 (Kaggle) |

### Built With

| Component | Tools |
|---|---|
| Core | Python ≥ 3.10, PyTorch (fp16; the T4 has no bf16) |
| LLM planner | [Qwen2.5-7B-Instruct-AWQ](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-AWQ) via [vLLM](https://github.com/vllm-project/vllm); fallback: 🤗 Transformers + bitsandbytes 4-bit |
| Text encoder | [sentence-transformers](https://www.sbert.net/) · [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) |
| KG embedding | ConvE (reimplemented; design follows [MultiHopKG](https://github.com/salesforce/MultiHopKG)) |
| RL | REINFORCE with action dropout |
| Config | YAML with `base:` inheritance and `${var}` interpolation |
| Compute | Google Colab / Kaggle Notebooks |
| Testing | pytest |

[⬆ Back to top](#llm-guided-kgqa)

---

## Datasets

| Dataset | KG | Train / Dev / Test | Source |
|---|---|---|---|
| **MetaQA** 1-hop | WikiMovies: 43k entities, 9 relations, 134k triples | 96,106 / 9,992 / 9,947 | [yuyuz/MetaQA](https://github.com/yuyuz/MetaQA)¹ |
| **MetaQA** 2-hop | same | 118,980 / 14,872 / 14,872 | 〃 |
| **MetaQA** 3-hop | same | 114,196 / 14,274 / 14,274 | 〃 |
| **PQ** (PathQuestion) 2H + 3H | Freebase subset: 13 relations | 5,684 / 711 / 711 | [zmtkeke/IRN](https://github.com/zmtkeke/IRN) |
| **PQL** (PathQuestion-Large) 2H + 3H | Freebase subset: 411 relations | 2,099 / 262 / 264 | [zmtkeke/IRN](https://github.com/zmtkeke/IRN) |

¹ Downloaded from the Hugging Face mirror [`camazlucas/MetaQA`](https://huggingface.co/datasets/camazlucas/MetaQA). The official Google Drive folder cannot be fetched by script. `prepare_metaqa.py` checks the split sizes against the official numbers above.

- **PathQuestion splits.** PathQuestion has no official split, so it is split randomly 8 : 1 : 1 (seed 42), following IRN.
- **Gold paths.** PathQuestion includes gold relation paths. We use them to measure how good the planner's decompositions are.
- **Subsets.** The prepared subsets are `metaqa-{1,2,3}hop`, `metaqa-mix`, `pq-{2h,3h,mix}`, and `pql-{2h,3h,mix}`.

All subsets are converted to one format in `data/processed/<subset>/`:

```text
kb.tsv                   head \t relation \t tail     (inverse edges r_inv are added at load time)
{train,dev,test}.jsonl   {"id", "question", "topic_entity", "answers": [...], "hops", "gold_path": [...] | null}
subq_train.jsonl         cached planner output: sub-questions, matched relations, cosine scores
```

Data is not committed to git. See [`data/README.md`](data/README.md) for details.

[⬆ Back to top](#llm-guided-kgqa)

---

## Project Structure

```text
LLM-guided-KGQA/
├── configs/                    # all hyperparameters
│   ├── data/                   #   metaqa.yaml, pathquestion.yaml
│   ├── kge/                    #   conve.yaml
│   ├── planner/                #   qwen2.5-7b-awq.yaml  (backend vllm|hf, τ, retries)
│   └── agent/                  #   pprr.yaml, ablation_no_pp.yaml, ablation_no_legat.yaml
├── prompts/                    # decompose.txt, redecompose.txt, llm_only.txt
├── scripts/                    # command-line entry points (notebooks call these)
│   ├── download_data.sh
│   ├── prepare_metaqa.py
│   ├── prepare_pathquestion.py
│   ├── run_planner.py          #   LLM decomposition, cached and resumable
│   ├── run_llm_only.py         #   LLM-only baseline + T4 speed/VRAM test
│   ├── train_kge.py
│   ├── train_agent.py
│   └── evaluate.py
├── src/kgqa/                   # the Python package
│   ├── config.py               #   YAML loader
│   ├── metrics.py              #   Hits@1, F1, per-hop breakdown
│   ├── results.py              #   append scores to outputs/results.csv
│   ├── data/                   #   KnowledgeGraph, QAExample
│   ├── planner/                #   LLM backends, output parsing, KG alignment
│   ├── encoders/               #   cached sentence encoder
│   ├── kge/                    #   ConvE
│   ├── agent/                  #   environment, policy, LEGAT, rewards
│   ├── baselines/              #   LLM-only, ToG-lite
│   └── utils/                  #   paths, seeding, GPU info
├── notebooks/                  # thin Colab/Kaggle runners: 00_setup_env … 06_baselines_llm
├── tests/                      # CPU-only unit tests
├── docs/                       # report, figures, paper-to-code mapping
├── data/                       # (git-ignored) raw/ and processed/
└── outputs/                    # (git-ignored) checkpoints, logs, predictions
```

> **Design rule:** all logic lives in `src/`. Notebooks only orchestrate. You edit code locally, push it, and the notebook picks it up with `git pull`.

[⬆ Back to top](#llm-guided-kgqa)

---

## Getting Started

### Prerequisites

- Python ≥ 3.10
- A CUDA GPU for the planner and for training. One **NVIDIA T4 (16 GB)** is enough.

### Installation

```bash
git clone https://github.com/Khang206206/LLM-guided-KGQA.git
cd LLM-guided-KGQA

pip install -e ".[dev]"        # core + pytest
pip install -e ".[llm]"        # Transformers/bitsandbytes planner backend
pip install vllm               # optional: faster planner backend (check T4 support)

python -m pytest -q            # sanity check (CPU)
```

### Running on Colab / Kaggle

Open [`notebooks/00_setup_env.ipynb`](notebooks/00_setup_env.ipynb), then run notebooks `01` → `05` in order. The first cell of every notebook:

- clones or pulls the repo and runs `pip install -e .`;
- points `KGQA_DATA_DIR` and `KGQA_OUTPUT_DIR` to **Google Drive** (Colab) or **`/kaggle/working`** (Kaggle), so data and checkpoints survive session resets.

| Notebook | Purpose |
|---|---|
| `00_setup_env` | Environment setup + unit tests |
| `01_data_exploration` | Download, preprocess, and inspect datasets |
| `02_train_kge` | Pretrain ConvE |
| `03_llm_decomposition` | Run the Qwen planner, cache sub-questions, measure decomposition quality |
| `04_train_agent` | Train the RL agent (resumable) |
| `05_eval_ablation` | Full model vs. w/o PP vs. w/o LEGAT |
| `06_baselines_llm` | **T4 smoke test**: backend choice, VRAM, speed; LLM-only baseline; planner time estimate |

> **Tip (Kaggle):** after running `01` and `03`, save `data/processed` as a private Kaggle Dataset. Later notebooks can then attach it instead of re-running the LLM.

### T4 Notes

- **Precision:** use fp16 everywhere; the T4 has no bf16.
- **Planner memory:** Qwen2.5-7B-AWQ needs about 5.5 GB of VRAM. Set `max_model_len: 4096`, because PQL prompts list 411 relations.
- **If vLLM fails on the T4** (compute capability 7.5): set `backend: hf` in `configs/planner/qwen2.5-7b-awq.yaml`. This loads the plain checkpoint in 4-bit with bitsandbytes and uses small batches.
- **Kaggle 2× T4:** set `tensor_parallel_size: 2`.

[⬆ Back to top](#llm-guided-kgqa)

---

## Usage

All scripts read `KGQA_DATA_DIR` and `KGQA_OUTPUT_DIR`. They default to `./data` and `./outputs`.

### 1. Data preparation

```bash
bash scripts/download_data.sh all        # or: pathquestion | metaqa
python scripts/prepare_pathquestion.py
python scripts/prepare_metaqa.py
```

### 2. LLM-only baseline and T4 smoke test

```bash
# loads the LLM once; 500 random test questions per dataset; logs Hits@1/F1 + s/question + VRAM
python scripts/run_llm_only.py --backend vllm --sample 500 \
    --datasets pq-mix pql-mix metaqa-1hop metaqa-2hop metaqa-3hop
```

### 3. LLM planning (sub-question decomposition)

```bash
# smoke test on 64 questions first: prints s/question and the estimated time for the full split
python scripts/run_planner.py --dataset pq-mix --split train --limit 64
# full run (resumable: already-planned ids are skipped)
python scripts/run_planner.py --dataset pq-mix --split train
```

Both scripts accept `--backend vllm|hf` to override the config.

### 4. Training

> 🚧 `train_kge.py` and `train_agent.py` are placeholders for now and raise `NotImplementedError` (see [Roadmap](#roadmap)). The commands below show the planned interface.

```bash
python scripts/train_kge.py   --dataset pq-mix
python scripts/train_agent.py --dataset pq-mix --config configs/agent/pprr.yaml --resume

# ablations
python scripts/train_agent.py --dataset pq-mix --config configs/agent/ablation_no_pp.yaml
python scripts/train_agent.py --dataset pq-mix --config configs/agent/ablation_no_legat.yaml
```

### 5. Evaluation

```bash
python scripts/evaluate.py --dataset pq-mix --split test \
  --predictions outputs/llm_only/pq-mix/predictions.jsonl \
  --only-predicted \
  --method llm-only            # optional: append the scores to outputs/results.csv
```

- **Predictions format:** one JSON object per line, `{"id": "...", "ranked": ["entity", ...], "predicted": ["entity", ...]}`.
  - `ranked` is used for **Hits@1**.
  - `predicted` is the answer set used for **F1**. It is optional and defaults to the top-1 entity.
- **Name matching:** entity names are normalized before matching (case, `_` vs. space, punctuation), so free-text LLM answers can be scored against KG names.
- **Per-hop breakdown:** scores are also reported for each number of hops.
- **`--only-predicted`:** scores only the questions that have a prediction. Use it for sampled runs; otherwise missing questions count as wrong.
- **Results table:** every logged run appends rows (overall + per hop) to `outputs/results.csv`.

[⬆ Back to top](#llm-guided-kgqa)

---

## Results

> 🚧 Experiments are in progress. The table will be filled in as runs finish.

Hits@1 (%) on the test sets:

| Method | MetaQA-3H | MetaQA-Mix | PQ-Mix | PQL-Mix |
|---|---|---|---|---|
| LLM-only, Qwen2.5-7B (no KG; 500-question sample) | – | – | – | – |
| RL baseline (MultiHopKG-style) | – | – | – | – |
| Ours w/o Progressive Planning | – | – | – | – |
| Ours w/o LEGAT | – | – | – | – |
| **Ours (full)** | – | – | – | – |
| *PPRR paper (GPT-4 planner), for reference* | *99.5* | – | *96.9* | *98.1* |

Planner quality on PathQuestion is the exact-match rate between the planner's matched relations and the gold path. It is reported in `notebooks/03_llm_decomposition.ipynb`.

[⬆ Back to top](#llm-guided-kgqa)

---

## Roadmap

- [x] Project scaffold: configs, scripts, notebooks, tests
- [x] MetaQA and PathQuestion pipelines, checked against official split sizes and gold-path reachability
- [x] LLM planner: vLLM/HF backends, KG-alignment check, resumable cache (not yet run on a GPU)
- [x] Evaluation: Hits@1, F1, per-hop breakdown, shared `results.csv`
- [x] LLM-only baseline + T4 smoke-test notebook (`06_baselines_llm`)
- [ ] Run the T4 smoke test on Colab/Kaggle: backend, VRAM, s/question, LLM-only scores
- [ ] Re-tune τ for bge-small using PathQuestion gold paths
- [ ] ConvE pretraining
- [ ] RL agent: environment, policy, sub-question reward
- [ ] LEGAT lookahead network and lookahead loss
- [ ] Ablations and remaining baselines (RL-only, ToG-lite)
- [ ] WebQSP, using pre-extracted subgraphs

[⬆ Back to top](#llm-guided-kgqa)

---

## License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.

Third-party projects are linked for reference only and are not included in this repository. If code is ever copied or closely adapted from them (e.g. MultiHopKG, BSD-3-Clause), its original license notice must be kept.

## Acknowledgments

- [salesforce/MultiHopKG](https://github.com/salesforce/MultiHopKG): design reference for RL path reasoning and ConvE reward shaping
- [IDEA-FinAI/ToG](https://github.com/IDEA-FinAI/ToG): Think-on-Graph, an LLM-on-KG baseline
- [yuyuz/MetaQA](https://github.com/yuyuz/MetaQA), [zmtkeke/IRN](https://github.com/zmtkeke/IRN): datasets
- README structure adapted from [Best-README-Template](https://github.com/othneildrew/Best-README-Template) and the [Papers with Code research-code template](https://github.com/paperswithcode/releasing-research-code)

## References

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
- Sun et al., 2024. *Think-on-Graph: Deep and Responsible Reasoning of Large Language Model on Knowledge Graph.* ICLR.
- Zhang et al., 2018. *Variational Reasoning for Question Answering with Knowledge Graph.* AAAI. (MetaQA)
- Zhou et al., 2018. *An Interpretable Reasoning Network for Multi-Relation Question Answering.* COLING. (PathQuestion)
- Dettmers et al., 2018. *Convolutional 2D Knowledge Graph Embeddings.* AAAI. (ConvE)

[⬆ Back to top](#llm-guided-kgqa)
