#!/usr/bin/env bash
# Download raw datasets into $KGQA_DATA_DIR/raw (default: ./data/raw).
# Usage: bash scripts/download_data.sh [pathquestion|metaqa|all]
set -euo pipefail
DATA_DIR="${KGQA_DATA_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data}"
RAW="$DATA_DIR/raw"
mkdir -p "$RAW"
what="${1:-all}"

if [[ "$what" == "pathquestion" || "$what" == "all" ]]; then
  # PathQuestion (PQ/PQL) from the IRN authors' repo
  PQ="$RAW/PathQuestion"; mkdir -p "$PQ"
  base="https://raw.githubusercontent.com/zmtkeke/IRN/master/PathQuestion"
  for f in PQ-2H.txt PQ-3H.txt PQL-2H.txt PQL-3H.txt 2H-kb.txt 3H-kb.txt PQL2-KB.txt PQL3-KB.txt readme.txt; do
    [[ -s "$PQ/$f" ]] || curl -fsSL "$base/$f" -o "$PQ/$f"
  done
  echo "PathQuestion -> $PQ"
fi

if [[ "$what" == "metaqa" || "$what" == "all" ]]; then
  # MetaQA: the official Google Drive folder (github.com/yuyuz/MetaQA) can't be fetched by gdown (nested folders),
  # so use the HF mirror camazlucas/MetaQA (same layout); prepare_metaqa.py checks split sizes against the paper.
  MQ="$RAW/MetaQA"
  hf="https://huggingface.co/datasets/camazlucas/MetaQA/resolve/main"
  mkdir -p "$MQ"
  [[ -s "$MQ/kb.txt" ]] || curl -fsSL "$hf/kb/kb.txt" -o "$MQ/kb.txt"
  for k in 1 2 3; do
    mkdir -p "$MQ/$k-hop/vanilla"
    for s in train dev test; do
      f="$MQ/$k-hop/vanilla/qa_$s.txt"
      [[ -s "$f" ]] || curl -fsSL "$hf/$k-hop/vanilla/qa_$s.txt" -o "$f"
    done
  done
  echo "MetaQA -> $MQ"
fi
