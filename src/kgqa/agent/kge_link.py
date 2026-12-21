"""ConvE -> agent: embedding initialisation (`use_kge_init`) and the soft terminal reward f_KGE (`use_soft_reward`)."""
import torch

from ..kge import ConvE


def load_conve(path, kg, device="cpu") -> ConvE:
    """Load conve.pt and check it was trained on exactly this KG (same entity / relation names AND ids)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    for kind, mine in (("entity2id", kg.entity2id), ("relation2id", kg.relation2id)):
        theirs = ck[kind]
        if theirs != mine:
            missing = sorted(set(mine) - set(theirs))[:3]
            extra = sorted(set(theirs) - set(mine))[:3]
            raise ValueError(f"{path}: {kind} does not match the KG (missing in ConvE: {missing}, only in ConvE: {extra}, "
                             f"sizes {len(theirs)} vs {len(mine)}, or same names with different ids)")
    c = ck["config"]
    model = ConvE(len(kg.entity2id), len(kg.relation2id), c["entity_dim"], c["relation_dim"], c["emb_dropout"],
                  c["hidden_dropout"], c["feat_dropout"], c["num_out_channels"], c["kernel_size"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval()


@torch.no_grad()
def init_embeddings_from_conve(policy, conve: ConvE, kg) -> None:
    """Copy ConvE rows into the policy's embeddings. Real ids 0..E-1 / 0..R-1 are copied as they are (the KG ids are
    shared); the special rows (NO_OP, PAD, START, pad entity) keep the policy's own init, PAD stays zero."""
    E, R = conve.entity_emb.num_embeddings, conve.relation_emb.num_embeddings
    if (E, R) != (len(kg.entity2id), len(kg.relation2id)):
        raise ValueError(f"ConvE has {E} entities / {R} relations, the KG has {len(kg.entity2id)} / {len(kg.relation2id)}")
    d = conve.entity_emb.embedding_dim
    if policy.entity_emb.embedding_dim != d or policy.relation_emb.embedding_dim != d:
        raise ValueError(f"policy embedding dims {policy.entity_emb.embedding_dim}/{policy.relation_emb.embedding_dim} != ConvE dim {d}")
    policy.entity_emb.weight[:E] = conve.entity_emb.weight.to(policy.entity_emb.weight)
    policy.relation_emb.weight[:R] = conve.relation_emb.weight.to(policy.relation_emb.weight)


class SoftReward:
    """f_KGE(e0, q, e_T) for the terminal reward of a rollout that missed the answer (paper Eq. 3).

    Our questions carry no single query relation, so f_KGE(e0, q, e_T) = max over relations r of sigmoid(ConvE(e0, r, e_T)):
    "how plausibly is e_T linked to the topic entity by some relation". It needs no answers and no question text.
    """

    def __init__(self, conve: ConvE, device, scale: float = 1.0):
        self.conve = conve.to(device).eval()
        self.num_rel = conve.num_relations
        self.scale = scale  # f_KGE is multiplied by this, so a miss never looks like a hit

    @torch.no_grad()
    def __call__(self, topics: torch.Tensor, finals: torch.Tensor, n_roll: int) -> torch.Tensor:
        """topics [Bq] (one per question), finals [Bq * n_roll] (rows grouped by question) -> [Bq * n_roll] in [0, 1]."""
        c = self.conve
        Bq, R = len(topics), self.num_rel
        e = topics.repeat_interleave(R)
        r = torch.arange(R, device=topics.device).repeat(Bq)
        x = c.encode_pair(e, r).view(Bq, R, -1)                                     # [Bq, R, d]
        t = finals.view(Bq, n_roll)
        logits = torch.einsum("qrd,qnd->qnr", x, c.entity_emb(t)) + c.bias[t][..., None]
        return self.scale * torch.sigmoid(logits).amax(-1).reshape(-1)
