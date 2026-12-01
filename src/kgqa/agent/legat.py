"""LEGAT: graph attention with lookahead evaluation (paper §3.3, Eq. 7-10).

g_j^{l+1} = f_m( sum_{i in N_j} n_i * m_ij ) + g_j^l,   n_i = tanh(W_b [g_i, m_ij] + b_b)
Lookahead loss: MSE(n_i, c_i),  c_i = mean_{k in N(i)} cos(r_k, sq*)  (sub-question aligned by hop distance)
"""
import torch
from torch import nn


class LEGATLayer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.score = nn.Linear(2 * dim, 1)
        self.f_m = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim), nn.LayerNorm(dim))

    def forward(self, g: torch.Tensor, messages: torch.Tensor, src: torch.Tensor, dst: torch.Tensor):
        """g: (N, d) node states; messages: (E, d) m_ij; src/dst: (E,) edge endpoints. Returns (g_new, n)."""
        raise NotImplementedError("TODO: n = tanh(score([g[src], messages])); scatter-add n*m into dst; residual")
