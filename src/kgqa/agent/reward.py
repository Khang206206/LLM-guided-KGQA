"""Rewards (paper §3.2).

Per-hop:  r_g = argmax_r cos(sq_h, r);  R_h = λ · cos(r_g, r_h)         (Eq. 1-2), λ decays (Eq. 14)
Terminal: 1 if e_T is a gold answer else f_KGE(e0, q, e_T)                (Eq. 3)
"""
import numpy as np


def lambda_at(episodes: int, init: float = 1.0, decay: float = 0.0003) -> float:
    """Decaying intermediate-reward coefficient (paper Eq. 14): init / (1 + decay · episodes). decay=0 -> constant."""
    return init / (1.0 + decay * episodes)


def hop_reward(subq_vec: np.ndarray, relation_vecs: np.ndarray, chosen: int, lam: float) -> float:
    """subq_vec: (d,), relation_vecs: (R, d) L2-normalised; chosen: relation id actually taken."""
    guide = int(np.argmax(relation_vecs @ subq_vec))
    return float(lam * relation_vecs[guide] @ relation_vecs[chosen])


def terminal_reward(pred_entity: int, answers: set[int], soft_score: float | None = None) -> float:
    if pred_entity in answers:
        return 1.0
    return float(soft_score) if soft_score is not None else 0.0
