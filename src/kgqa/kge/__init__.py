"""ConvE KG embeddings (Dettmers et al., 2018; MultiHopKG-compatible 1-N training)."""
from .splits import split_triples

try:
    from .conve import ConvE, build_true_tails, evaluate_filtered
except ImportError:  # allows pure-Python utilities when torch is absent
    ConvE = None
    build_true_tails = None
    evaluate_filtered = None

__all__ = ["ConvE", "build_true_tails", "evaluate_filtered", "split_triples"]
