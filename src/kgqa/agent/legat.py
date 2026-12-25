"""LEGAT: graph attention with lookahead evaluation (paper §3.3, Eq. 7-10).

Message passing & lookahead scoring:
    m_{ji} = W_e g_i + W_r e_r + b_m                                         (Eq. 7)
    n_{ji} = tanh(W_b [g_i; m_{ji}] + b_b)                                   (Eq. 8)
    g_j^{l+1} = f_m( sum_{i in N_j} n_{ji} * m_{ji} ) + g_j^l                (Eq. 9)
Lookahead supervision:
    c_{ji} = mean_{k in N_real(i)} cos(r_k, sq*)                             (Eq. 10)
    L_lookahead = MSE(n, c) over valid (mask=True) outgoing edges.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["LEGATLayer", "LEGAT", "lookahead_targets", "lookahead_loss"]


def _select_neighbors(
    rel: torch.Tensor,
    ent: torch.Tensor,
    mask: torch.Tensor,
    max_neighbors: int,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep at most `max_neighbors` valid outgoing edges per node (never selects masked edges ahead of valid ones)."""
    width = rel.shape[1]
    if width <= max_neighbors:
        return rel, ent, mask
    if training:
        priority = torch.where(
            mask,
            torch.rand(mask.shape, device=mask.device, dtype=torch.float32),
            torch.full(mask.shape, -1.0, device=mask.device, dtype=torch.float32),
        )
    else:
        pos = torch.arange(width, 0, -1, device=mask.device, dtype=torch.float32)
        priority = torch.where(mask, pos.unsqueeze(0), torch.full_like(pos.unsqueeze(0).expand_as(mask), -1.0))
    idx = priority.topk(max_neighbors, dim=-1).indices
    return rel.gather(1, idx), ent.gather(1, idx), mask.gather(1, idx)


class LEGATLayer(nn.Module):
    """Single LEGAT message-passing layer using algebraic score factorization and F.embedding_bag aggregation.

    Algebraic factorization of Eq. 7-8 avoids materializing any [B, K, dim] tensor:
        m_{ji} = u_i + v_r,   where u_i = W_e g_i + b_m,  v_r = W_r e_r
        n_{ji} = tanh((alpha_i + beta_r) / sqrt(dim)),
            alpha_i = w_g^T g_i + w_m^T u_i + b_s,   beta_r = w_m^T v_r
        sum_k n_{j,k} m_{j,k} = sum_k n_{j,k} u_{i_k} + sum_k n_{j,k} v_{r_k}
    The 1/sqrt(dim) only rescales W_b, b_b. Without it a couple of Adam steps push every score to +-1, where tanh has
    no gradient left and the lookahead loss stops moving.
    """

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.msg_ent = nn.Linear(dim, dim)
        self.msg_rel = nn.Linear(dim, dim, bias=False)
        self.score_g = nn.Linear(dim, 1)
        self.score_m = nn.Linear(dim, 1, bias=False)
        self.f_m = nn.Sequential(
            nn.Linear(dim, dim),
            nn.ReLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )

    def forward(
        self,
        g_nodes: torch.Tensor,
        g_dst: torch.Tensor,
        rel_vecs: torch.Tensor,
        rel_ids: torch.Tensor,
        ent_local: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute updated states for destination nodes and per-edge lookahead scores.

        Args:
            g_nodes: [V, dim] states of all active source/neighbor nodes.
            g_dst: [U, dim] current states of destination nodes (for residual connection).
            rel_vecs: [R_total, dim] embeddings of all relations (real + NO_OP + PAD + START).
            rel_ids: [U, K] relation ids for each outgoing edge of destination nodes.
            ent_local: [U, K] local indices into `g_nodes` for each destination edge's target entity.
            edge_mask: [U, K] bool mask indicating valid outgoing edges.

        Returns:
            (g_new [U, dim], n [U, K]) with n == 0 wherever edge_mask is False.
        """
        U, K = rel_ids.shape
        if U == 0:
            return g_dst, g_dst.new_zeros((0, K))

        mask = edge_mask.bool()
        safe_ent = ent_local.masked_fill(~mask, 0)
        safe_rel = rel_ids.masked_fill(~mask, 0)

        u = self.msg_ent(g_nodes)                                           # [V, dim]
        v = self.msg_rel(rel_vecs)                                          # [R_total, dim]
        alpha = (self.score_g(g_nodes) + self.score_m(u)).squeeze(-1)       # [V]
        beta = self.score_m(v).squeeze(-1)                                  # [R_total]

        raw_score = (alpha[safe_ent] + beta[safe_rel]) / math.sqrt(self.dim)  # [U, K]
        n = torch.tanh(raw_score) * mask.to(raw_score.dtype)                # [U, K], exact 0 on masked edges

        w = n.to(u.dtype)
        agg = F.embedding_bag(safe_ent, u, mode="sum", per_sample_weights=w)
        agg = agg + F.embedding_bag(safe_rel, v.to(u.dtype), mode="sum", per_sample_weights=w)

        has_edge = mask.any(dim=-1, keepdim=True).to(g_dst.dtype)
        # f_m runs in fp32: on hub nodes its hidden values grow past the fp16 range (65504) and turn into NaN.
        with torch.autocast(agg.device.type, enabled=False):
            update = self.f_m(agg.float())
        g_new = g_dst + has_edge * update.to(g_dst.dtype)
        return g_new, n


class LEGAT(nn.Module):
    """Multi-layer Lookahead-Enhanced Graph Attention Network (paper §3.3, Eq. 7-9)."""

    def __init__(self, dim: int = 200, layers: int = 2, max_neighbors: int = 32):
        super().__init__()
        if layers < 1:
            raise ValueError(f"layers must be >= 1, got {layers}")
        if max_neighbors < 1:
            raise ValueError(f"max_neighbors must be >= 1, got {max_neighbors}")
        self.dim = dim
        self.num_layers = layers
        self.max_neighbors = max_neighbors
        self.layers = nn.ModuleList([LEGATLayer(dim) for _ in range(layers)])

    def forward(
        self,
        entities: torch.Tensor,
        action_rel: torch.Tensor,
        action_ent: torch.Tensor,
        action_mask: torch.Tensor,
        entity_emb: nn.Embedding,
        relation_emb: nn.Embedding,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute LEGAT node states g [B, dim] and edge lookahead scores n [B, K].

        Args:
            entities: LongTensor[B] of current entity ids.
            action_rel: LongTensor[E+1, K] KGEnv outgoing relation table.
            action_ent: LongTensor[E+1, K] KGEnv outgoing target entity table.
            action_mask: BoolTensor[E+1, K] KGEnv valid action mask.
            entity_emb: policy entity nn.Embedding.
            relation_emb: policy relation nn.Embedding.

        Returns:
            (g [B, dim], n [B, K]) where n is 0 wherever action_mask[entities] is False.
        """
        B = entities.shape[0]
        K = action_rel.shape[1]
        if B == 0:
            dtype = entity_emb.weight.dtype
            return entities.new_zeros((0, self.dim), dtype=dtype), entities.new_zeros((0, K), dtype=dtype)

        device = entities.device
        # Deduplicate root entities across rollouts (e.g. 128 questions x 20 rollouts -> <= 128 unique at t=0).
        roots, root_inv = torch.unique(entities, return_inverse=True)

        # Build active subgraph hierarchy from top layer (L-1, full K) down to layer 0 (capped at max_neighbors).
        layer_specs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        dst_ids = roots
        for layer_idx in range(self.num_layers - 1, -1, -1):
            rel = action_rel[dst_ids]
            ent = action_ent[dst_ids]
            mask = action_mask[dst_ids].bool()
            if layer_idx < self.num_layers - 1:
                rel, ent, mask = _select_neighbors(rel, ent, mask, self.max_neighbors, self.training)
            layer_specs.append((dst_ids, rel, ent, mask))
            valid_nbrs = ent[mask]
            dst_ids = torch.unique(torch.cat([dst_ids, valid_nbrs])) if valid_nbrs.numel() else dst_ids

        layer_specs.reverse()  # now ordered layer 0 .. L-1

        node_ids = dst_ids
        g_cur = entity_emb(node_ids)
        rel_vecs = relation_emb(torch.arange(relation_emb.num_embeddings, device=device))

        n_out = None
        for layer, (dst, rel, ent, mask) in zip(self.layers, layer_specs):
            dst_local = torch.searchsorted(node_ids, dst)
            # Replace masked targets with node_ids[0] so searchsorted never reads out-of-bounds/garbage ids.
            safe_ent_ids = torch.where(mask, ent, node_ids[0])
            ent_local = torch.searchsorted(node_ids, safe_ent_ids)
            g_cur, n_out = layer(g_cur, g_cur[dst_local], rel_vecs, rel, ent_local, mask)
            node_ids = dst

        assert n_out is not None
        return g_cur[root_inv], n_out[root_inv]


@torch.no_grad()
def lookahead_targets(
    next_entities: torch.Tensor,
    action_rel: torch.Tensor,
    action_mask: torch.Tensor,
    relation_text_vecs: torch.Tensor,
    subq_vecs: torch.Tensor,
    center: bool = False,
) -> torch.Tensor:
    """Compute Eq. 10 lookahead targets c [B, K] = mean_{r in N_real(e)} cos(r, sq*).

    Column 0 of action_rel is NO_OP (rel_id = R) and padded slots have pad_rel = R + 1, pad_ent = E.
    Since `relation_text_vecs` has R rows (real relations 0..R-1), NO_OP and pad_rel are excluded;
    entities with no real outgoing edges (including pad_ent) receive target 0.
    center=True subtracts the mean cosine of sq* to all relations (as the PP reward does): e5 cosines are all ~0.8, so
    the raw target is nearly the same number for every edge.
    """
    B, K = next_entities.shape
    if B == 0 or K == 0:
        return subq_vecs.new_zeros((B, K), dtype=torch.float32)

    R = relation_text_vecs.shape[0]
    rel_vecs = F.normalize(relation_text_vecs.float(), dim=-1, eps=1e-12)
    sq = F.normalize(subq_vecs.float(), dim=-1, eps=1e-12)

    # Deduplicate destination entities and compute mean normalized relation vector per unique entity.
    uniq_e, inv_e = torch.unique(next_entities, return_inverse=True)
    rel = action_rel[uniq_e]
    mask = action_mask[uniq_e].bool()
    real_mask = mask & (rel >= 0) & (rel < R)
    safe_rel = rel.masked_fill(~real_mask, 0)
    weights = real_mask.float()

    sum_vec = F.embedding_bag(safe_rel, rel_vecs, mode="sum", per_sample_weights=weights)   # [U, d]
    counts = weights.sum(dim=-1, keepdim=True)                                              # [U, 1]
    mean_vec = sum_vec / counts.clamp(min=1.0)                                              # [U, d]
    if center:
        mean_vec = mean_vec - rel_vecs.mean(0) * (counts > 0)

    # Chunk dot product along B to keep memory bounded when B=2560, K=256, d=384.
    out = torch.empty((B, K), device=next_entities.device, dtype=torch.float32)
    chunk_size = 64
    for s in range(0, B, chunk_size):
        e = min(s + chunk_size, B)
        out[s:e] = (mean_vec[inv_e[s:e]] * sq[s:e, None, :]).sum(dim=-1)
    return out


def lookahead_loss(n: torch.Tensor, c: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """MSE loss between predicted lookahead scores `n` and targets `c` over valid (mask=True) positions."""
    m = mask.bool()
    if not m.any():
        return (n * 0.0).sum()
    return F.mse_loss(n[m].float(), c[m].float())
