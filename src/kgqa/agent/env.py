"""KG environment for the agent.

State  S_t = (q, e0, e_t, h_t); actions A_t = outgoing (r, e) edges of e_t plus a self-loop "NO_OP"
so the agent can stop early on questions with fewer hops than max_hops.
"""
from ..data.kg import KnowledgeGraph


class KGEnv:
    def __init__(self, kg: KnowledgeGraph, max_hops: int, max_actions: int = 256):
        self.kg = kg
        self.max_hops = max_hops
        self.max_actions = max_actions  # cap on fan-out (MetaQA hubs can have thousands of edges)

    def action_space(self, entity: int):
        raise NotImplementedError("TODO: padded batched action tensors (see MultiHopKG knowledge_graph.py)")
