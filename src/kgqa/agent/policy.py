"""Policy network π(a_t | S_t) = A* · W_c · ReLU(W_d [h_t; q_t; g_{e_t}])   (paper Eq. 4-6, 11).

- q: frozen token vectors; per-step projection q^(t) = tanh(W_t q)                      (Eq. 4)
- q_t: attention over question tokens conditioned on each candidate relation r*        (Eq. 5-6)
- h_t: LSTM over previously taken relations
- g_{e_t}: LEGAT node state of the current entity (legat_layers > 0; zeros when LEGAT is off, K5)
Without LEGAT the current entity is NOT part of the state (g_t = 0); position enters only through the action mask and the
action vectors [relation; entity]. See docs/agent-design.md section 5.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .legat import LEGAT


class PolicyNet(nn.Module):
    def __init__(self, num_entities: int, num_relations: int, pad_ent: int, pad_rel: int, start_rel: int,
                 max_hops: int = 3, q_dim: int = 384, entity_dim: int = 200, relation_dim: int = 200,
                 history_dim: int = 200, hidden_dim: int = 256, legat_dim: int = 200,
                 legat_layers: int = 0, legat_max_neighbors: int = 32):
        super().__init__()
        self.pad_ent, self.pad_rel, self.start_rel = pad_ent, pad_rel, start_rel
        self.num_rel_total = num_relations + 3  # real + NO_OP + PAD + START
        self.entity_emb = nn.Embedding(num_entities + 1, entity_dim, padding_idx=pad_ent)
        self.relation_emb = nn.Embedding(self.num_rel_total, relation_dim, padding_idx=pad_rel)
        self.q_projs = nn.ModuleList([nn.Linear(q_dim, relation_dim) for _ in range(max_hops)])
        self.history_lstm = nn.LSTMCell(relation_dim, history_dim)
        self.W_dh = nn.Linear(history_dim, hidden_dim)             # W_d split by input block (bias lives here)
        self.W_dq = nn.Linear(relation_dim, hidden_dim, bias=False)
        self.W_dg = nn.Linear(legat_dim, hidden_dim, bias=False)
        self.W_c = nn.Linear(hidden_dim, relation_dim + entity_dim)
        self.legat_dim = legat_dim
        for emb in (self.entity_emb, self.relation_emb):  # small start (as MultiHopKG): unit-variance rows saturate the softmax
            nn.init.xavier_normal_(emb.weight)
            with torch.no_grad():
                emb.weight[emb.padding_idx].zero_()
        self.legat = None
        if legat_layers:  # created last, so the weights above start the same with and without LEGAT
            if not entity_dim == relation_dim == legat_dim:
                raise ValueError(f"LEGAT shares the embeddings: entity_dim, relation_dim and legat_dim must match, "
                                 f"got {entity_dim}, {relation_dim}, {legat_dim}")
            self.legat = LEGAT(legat_dim, legat_layers, legat_max_neighbors)

    def project_questions(self, step: int, q_tokens: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.q_projs[step](q_tokens))

    def init_history(self, batch_size: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        start = torch.full((batch_size,), self.start_rel, dtype=torch.long, device=device)
        return self.update_history(start, None)

    def update_history(self, rel_ids: torch.Tensor, state):
        return self.history_lstm(self.relation_emb(rel_ids), state)

    def step(self, step: int, state, q_proj: torch.Tensor, q_mask: torch.Tensor, q_batch_idx: torch.Tensor,
             rel_ids: torch.Tensor, ent_ids: torch.Tensor, action_mask: torch.Tensor, g_t=None,
             action_dropout: float = 0.0):
        """-> (log_probs [B,K] float32, eff_mask [B,K]). q_proj/q_mask are per original question; q_batch_idx maps rows to them."""
        h = state[0]
        B, K = rel_ids.shape
        # attention only on unique (question, relation) pairs among valid actions
        keys = q_batch_idx[:, None] * self.num_rel_total + rel_ids
        uniq, inverse = torch.unique(keys[action_mask], return_inverse=True)
        u_q, u_r = uniq // self.num_rel_total, uniq % self.num_rel_total
        qp = q_proj[u_q]                                                       # [M, L, D]
        scores = torch.einsum("mld,md->ml", qp, self.relation_emb(u_r)) / math.sqrt(qp.shape[-1])
        scores = scores.masked_fill(~q_mask[u_q], float("-inf")).softmax(-1)
        ctx = torch.einsum("ml,mld->md", scores, qp)                          # u_q_t [M, D]
        wq = self.W_dq(ctx)                                                    # [M, hidden]
        pre = wq.new_zeros(B, K, wq.shape[-1])
        pre[action_mask] = wq[inverse]
        if g_t is None:
            g_t = h.new_zeros(B, self.legat_dim)
        pre = F.relu(pre + (self.W_dh(h) + self.W_dg(g_t))[:, None, :])
        act = torch.cat([self.relation_emb(rel_ids), self.entity_emb(ent_ids)], dim=-1)  # [B, K, 400]
        logits = (self.W_c(pre) * act).sum(-1).float()

        eff_mask = action_mask.clone()
        if self.training and action_dropout > 0:
            drop = torch.rand(B, K, device=rel_ids.device) < action_dropout
            drop[:, 0] = False                                                # never drop NO_OP
            eff_mask &= ~drop
        return F.log_softmax(logits.masked_fill(~eff_mask, -1e9), dim=-1), eff_mask
