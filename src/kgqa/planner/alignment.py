"""KG-alignment check (paper §3.1): every sub-question must match some KG relation with cos >= tau."""
import numpy as np

from ..encoders import TextEncoder


def align_subquestions(
    subquestions: list[str], relation_texts: list[str], encoder: TextEncoder, tau: float
) -> tuple[list[int], list[float], list[str]]:
    """Return (best relation index per sub-question, its cosine, unmatched sub-questions)."""
    if not subquestions:
        return [], [], []
    sims = encoder.encode(subquestions) @ encoder.encode(relation_texts).T
    best = sims.argmax(axis=1)
    scores = sims[np.arange(len(subquestions)), best]
    unmatched = [sq for sq, s in zip(subquestions, scores) if s < tau]
    return best.tolist(), scores.tolist(), unmatched
