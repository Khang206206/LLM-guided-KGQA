"""Resolve data/output dirs. On Colab/Kaggle point them at Drive or /kaggle/working via env vars."""
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.environ.get("KGQA_DATA_DIR", REPO_ROOT / "data"))
OUTPUT_DIR = Path(os.environ.get("KGQA_OUTPUT_DIR", REPO_ROOT / "outputs"))
