"""Lightweight on purpose: importing kgqa.utils must not import torch (notebook kernels stay torch-free)."""
from .paths import DATA_DIR, OUTPUT_DIR, REPO_ROOT

__all__ = ["DATA_DIR", "OUTPUT_DIR", "REPO_ROOT"]
