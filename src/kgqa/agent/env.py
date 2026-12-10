"""KG environment for the agent.

State  S_t = (q, e0, e_t, h_t); actions A_t = outgoing (r, e) edges of e_t plus a self-loop "NO_OP"
so the agent can stop early on questions with fewer hops than max_hops.

Edges live in padded tensors [E+1, max_actions] so a whole batch of rollouts looks up its actions in one gather.
Special ids sit after the real ones (the KnowledgeGraph ids stay untouched, so ConvE embeddings can be loaded by id):
    no_op_rel = R, pad_rel = R+1, start_rel = R+2, pad_ent = E.
"""
import numpy as np
import torch

from ..data.kg import KnowledgeGraph
from ..data.qa import QAExample


class KGEnv:
    def __init__(self, kg: KnowledgeGraph, max_hops: int = 3, max_actions: int = 256, seed: int = 42):
        self.kg = kg
        self.max_hops = max_hops
        self.max_actions = max_actions  # cap on fan-out incl. NO_OP (MetaQA hubs can have thousands of edges)
        self.seed = seed
        self.num_entities = len(kg.entity2id)
        self.num_relations = len(kg.relation2id)
        self.no_op_rel = self.num_relations
        self.pad_rel = self.num_relations + 1
        self.start_rel = self.num_relations + 2
        self.pad_ent = self.num_entities
        self._build_action_tables()

    def _build_action_tables(self) -> None:
        E, A = self.num_entities, self.max_actions
        rel = np.full((E + 1, A), self.pad_rel, dtype=np.int64)
        ent = np.full((E + 1, A), self.pad_ent, dtype=np.int64)
        mask = np.zeros((E + 1, A), dtype=bool)
        for e in range(E):
            edges = sorted(self.kg.neighbors(e))
            if len(edges) > A - 1:  # fixed sample, same table for training and evaluation; never uses answers
                keep = np.random.default_rng(self.seed + e).choice(len(edges), A - 1, replace=False)
                edges = [edges[i] for i in sorted(keep)]
            row = [(self.no_op_rel, e)] + edges
            rel[e, : len(row)] = [r for r, _ in row]
            ent[e, : len(row)] = [t for _, t in row]
            mask[e, : len(row)] = True
        self._np = (rel, ent, mask)  # CPU copies for count_unreachable (the tensors may move to the GPU)
        self.action_rel, self.action_ent, self.action_mask = map(torch.from_numpy, (rel, ent, mask))

    def to(self, device) -> "KGEnv":
        self.action_rel, self.action_ent, self.action_mask = (
            t.to(device) for t in (self.action_rel, self.action_ent, self.action_mask))
        return self

    def actions(self, entities: torch.Tensor):
        """entities [B] -> (rel [B,K], ent [B,K], mask [B,K]); K = widest row in the batch."""
        mask = self.action_mask[entities]
        k = max(1, int(mask.sum(-1).max()))
        return self.action_rel[entities][:, :k], self.action_ent[entities][:, :k], mask[:, :k]

    def count_unreachable(self, examples: list[QAExample]) -> tuple[int, int]:
        """Questions whose answers can't be reached in max_hops steps on the truncated table."""
        _, ent, mask = self._np
        bad = 0
        for ex in examples:
            answers = {self.kg.entity2id[a] for a in ex.answers if a in self.kg.entity2id}
            topic = self.kg.entity2id.get(ex.topic_entity)
            frontier = {topic} if topic is not None else set()
            for _ in range(self.max_hops):
                frontier = {int(t) for e in frontier for t, m in zip(ent[e], mask[e]) if m}
            bad += not (frontier & answers)
        return bad, len(examples)

    def follow_relation_path(self, topic_entity: int, rel_path: list[int]) -> set[int]:
        """Entities reached by a relation sequence on the FULL (untruncated) KG; NO_OP keeps the set."""
        current = {topic_entity}
        for r in rel_path:
            if r == self.no_op_rel:
                continue
            current = {t for e in current for rr, t in self.kg.neighbors(e) if rr == r}
        return current
