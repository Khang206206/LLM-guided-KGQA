"""ConvE model (Dettmers et al., 2018) and filtered link-prediction evaluation."""
import math
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F


def _factor_2d(dim: int) -> tuple[int, int]:
    """Factor `dim` into (h, w) with h >= w and h * w == dim (20x10 for dim=200)."""
    for w in range(int(math.isqrt(dim)), 0, -1):
        if dim % w == 0:
            return dim // w, w
    return dim, 1


class ConvE(nn.Module):
    """2D convolutional KG embedding model for 1-N scoring and soft terminal rewards."""

    def __init__(
        self,
        num_entities: int,
        num_relations: int,
        entity_dim: int = 200,
        relation_dim: int = 200,
        emb_dropout: float = 0.3,
        hidden_dropout: float = 0.3,
        feat_dropout: float = 0.2,
        num_out_channels: int = 32,
        kernel_size: int = 3,
    ):
        super().__init__()
        if entity_dim != relation_dim:
            raise ValueError(f"ConvE requires entity_dim == relation_dim, got {entity_dim} vs {relation_dim}")
        self.num_entities = num_entities
        self.num_relations = num_relations
        self.entity_dim = entity_dim
        self.emb_h, self.emb_w = _factor_2d(entity_dim)

        self.entity_emb = nn.Embedding(num_entities, entity_dim)
        self.relation_emb = nn.Embedding(num_relations, relation_dim)
        nn.init.xavier_normal_(self.entity_emb.weight)
        nn.init.xavier_normal_(self.relation_emb.weight)

        self.inp_drop = nn.Dropout(emb_dropout)
        self.feat_drop = nn.Dropout2d(feat_dropout)
        self.hid_drop = nn.Dropout(hidden_dropout)

        self.bn0 = nn.BatchNorm2d(1)
        self.conv1 = nn.Conv2d(1, num_out_channels, kernel_size=(kernel_size, kernel_size), padding=0)
        self.bn1 = nn.BatchNorm2d(num_out_channels)
        self.bn2 = nn.BatchNorm1d(entity_dim)

        conv_h = 2 * self.emb_h - kernel_size + 1
        conv_w = self.emb_w - kernel_size + 1
        if conv_h <= 0 or conv_w <= 0:
            raise ValueError(f"kernel_size={kernel_size} too large for reshaped ({2 * self.emb_h}, {self.emb_w})")
        self.fc = nn.Linear(num_out_channels * conv_h * conv_w, entity_dim)
        self.bias = nn.Parameter(torch.zeros(num_entities))

    def encode_pair(self, e_idx: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
        """Encode (head, relation) pairs into a vector of shape (B, entity_dim)."""
        e = self.entity_emb(e_idx).view(-1, 1, self.emb_h, self.emb_w)
        r = self.relation_emb(r_idx).view(-1, 1, self.emb_h, self.emb_w)
        x = torch.cat([e, r], dim=2)  # (B, 1, 2*H, W)
        x = self.bn0(x)
        x = self.inp_drop(x)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.feat_drop(x)
        x = x.flatten(1)
        x = self.fc(x)
        x = self.hid_drop(x)
        if x.size(0) > 1 or not self.training:
            x = self.bn2(x)
        return F.relu(x)

    def forward(self, e_idx: torch.Tensor, r_idx: torch.Tensor) -> torch.Tensor:
        """Return logits over all entities: shape (B, num_entities)."""
        x = self.encode_pair(e_idx, r_idx)
        return torch.matmul(x, self.entity_emb.weight.t()) + self.bias

    @torch.no_grad()
    def score_triple(self, e_idx: torch.Tensor, r_idx: torch.Tensor, t_idx: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probability f(e, r, t) in [0, 1] for specific tail entities."""
        was_training = self.training
        self.eval()  # no dropout or BatchNorm updates, whatever mode the caller left the model in
        x = self.encode_pair(e_idx, r_idx)
        t_emb = self.entity_emb(t_idx)
        logits = (x * t_emb).sum(dim=-1) + self.bias[t_idx]
        self.train(was_training)
        return torch.sigmoid(logits)


@torch.no_grad()
def evaluate_filtered(
    model: ConvE,
    triples: list[tuple[int, int, int]],
    all_true_tails: dict[tuple[int, int], set[int]],
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Compute filtered MRR and Hits@{1,3,10} on (h, r, t) triples."""
    model.eval()
    ranks: list[float] = []
    for start in range(0, len(triples), batch_size):
        batch = triples[start : start + batch_size]
        h = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
        r = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
        scores = model(h, r)  # (B, E)
        if not torch.isfinite(scores).all():
            raise ValueError("ConvE produced non-finite scores; training has diverged")

        for i, (hi, ri, ti) in enumerate(batch):
            target_score = scores[i, ti].item()
            filt = all_true_tails.get((hi, ri), set())
            if filt:
                mask_ids = [idx for idx in filt if idx != ti]
                if mask_ids:
                    scores[i, mask_ids] = -1e9
            higher = int((scores[i] > target_score).sum().item())
            ties = int((scores[i] == target_score).sum().item()) - 1  # excluding the target itself
            rank = 1 + higher + ties / 2
            ranks.append(rank)

    n = max(len(ranks), 1)
    return {
        "mrr": sum(1.0 / r for r in ranks) / n,
        "hits@1": sum(1 for r in ranks if r <= 1) / n,
        "hits@3": sum(1 for r in ranks if r <= 3) / n,
        "hits@10": sum(1 for r in ranks if r <= 10) / n,
    }


def build_true_tails(triples: list[tuple[int, int, int]]) -> dict[tuple[int, int], set[int]]:
    """Map (h_id, r_id) -> set of true tail entity ids."""
    out: dict[tuple[int, int], set[int]] = defaultdict(set)
    for h, r, t in triples:
        out[(h, r)].add(t)
    return dict(out)
