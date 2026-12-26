"""Progressive-Planning reward (paper §3.2, Eq. 1-2, 14): per-hop reward from the planner's sub-questions.

R_h = λ · cos(r_g, r_h). r_g is the relation the planner chose for the hop (guide="plan", the default config) or, as in the
paper, argmax_r cos(sq_h, r) (guide="cosine"; see reward.hop_reward, which this module vectorises).
Questions without a valid plan, and hops the plan does not have, get 0. λ decays with the number of
questions (episodes) trained so far; see reward.lambda_at.
"""
import json
import os
from pathlib import Path

import numpy as np
import torch

from ..data.kg import relation_to_text


class PPReward:
    def __init__(self, guide_vecs: torch.Tensor, rel_table: torch.Tensor, row_of: dict[str, int], center: bool = False,
                 subq_vecs: torch.Tensor | None = None):
        self.guide_vecs = guide_vecs  # [Q, T, d] r_g per question and hop (0 where there is no sub-question)
        self.rel_table = rel_table    # [R + 3, d] unit relation vectors; NO_OP / PAD / START rows are 0
        self.row_of = row_of          # question id -> row in guide_vecs (valid plans only)
        self.num_real = rel_table.shape[0] - 3
        self.subq_vecs = subq_vecs    # [Q, T, d] sub-question vectors (LEGAT lookahead targets); None unless asked for
        # optional centring: e5 cosines between relation texts are all ~0.87, so the raw reward is mostly "took a real
        # relation (>=0.8) rather than NO_OP (0)". Subtracting the mean cosine of r_g to all relations makes a random
        # relation worth 0 on average, like NO_OP.
        self.center = center
        self.offset = (guide_vecs @ rel_table[: self.num_real].T).mean(-1)  # [Q, T]

    @classmethod
    def build(cls, subq_path, examples, kg, encoder, max_hops: int = 3, cache_path=None,
              center: bool = False, guide: str = "cosine", keep_subq: bool = False) -> "PPReward":
        """examples: the training questions. Valid plans = rows with valid=true and one sub-question per relation.
        guide="cosine": r_g = argmax_r cos(sub-question, r) as in the paper (Eq. 1).
        guide="plan":   r_g = the relation the planner chose (already checked against the KG), no sub-question encoding.
        keep_subq=True: also encode and keep the sub-question vectors (needed by the LEGAT lookahead loss)."""
        want = {ex.id for ex in examples}
        plans = {}
        for line in Path(subq_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r["id"] in want and r.get("valid") is True and 0 < len(r["subquestions"]) == len(r["relations"]) <= max_hops:
                    plans[r["id"]] = (r["subquestions"], r["relations"])
        ids = sorted(plans)
        rel_vecs = encoder.encode([relation_to_text(r) for r in kg.relations], kind="passage")  # [R, d], unit norm
        rel_vecs = torch.from_numpy(np.asarray(rel_vecs, dtype=np.float32))
        if guide not in ("cosine", "plan"):
            raise ValueError(f"guide must be 'cosine' or 'plan', got {guide!r}")
        sub = None
        if guide == "cosine" or keep_subq:
            sub = cls._encode_subquestions(ids, plans, encoder, max_hops, rel_vecs.shape[1], cache_path)
        kept = sub.half() if keep_subq else None
        if guide == "plan":
            gid = torch.full((len(ids), max_hops), -1, dtype=torch.long)
            for row, i in enumerate(ids):
                for h, name in enumerate(plans[i][1]):
                    gid[row, h] = kg.relation2id.get(name, -1)
            guide_vecs = rel_vecs[gid.clamp(min=0)] * (gid >= 0)[..., None]
            table = torch.cat([rel_vecs, torch.zeros(3, rel_vecs.shape[1])])
            return cls(guide_vecs, table, {i: row for row, i in enumerate(ids)}, center, kept)
        hop_exists = sub.abs().sum(-1) > 0
        guide = (sub @ rel_vecs.T).argmax(-1)                                  # [Q, T]
        guide_vecs = rel_vecs[guide] * hop_exists[..., None]
        n_special = 3  # NO_OP, PAD, START
        table = torch.cat([rel_vecs, torch.zeros(n_special, rel_vecs.shape[1])])
        return cls(guide_vecs, table, {i: row for row, i in enumerate(ids)}, center, kept)

    @staticmethod
    def _encode_subquestions(ids, plans, encoder, max_hops: int, dim: int, cache_path) -> torch.Tensor:
        """[len(ids), max_hops, dim] sub-question vectors (0 where the plan has no such hop), cached on disk."""
        cache = Path(cache_path) if cache_path else None
        if cache and cache.exists():
            ck = torch.load(cache, map_location="cpu")
            if ck["ids"] == ids:
                return ck["vecs"].float()  # otherwise stale (different plans): re-encode and overwrite
        texts = sorted({t for i in ids for t in plans[i][0]})
        vec = dict(zip(texts, torch.from_numpy(np.asarray(encoder.encode(texts, kind="query"), dtype=np.float32))))
        sub = torch.zeros(len(ids), max_hops, dim)
        for row, i in enumerate(ids):
            for h, t in enumerate(plans[i][0]):
                sub[row, h] = vec[t]
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_name(f"{cache.name}.{os.getpid()}.tmp")  # seeds training in parallel share this file
            torch.save({"ids": ids, "vecs": sub.half()}, tmp)
            tmp.replace(cache)
        return sub

    def rows(self, examples) -> torch.Tensor:
        """Row of each example's plan, -1 if it has none (invalid plan)."""
        return torch.tensor([self.row_of.get(ex.id, -1) for ex in examples], dtype=torch.long)

    def to(self, device) -> "PPReward":
        self.guide_vecs, self.rel_table, self.offset = (t.to(device) for t in (self.guide_vecs, self.rel_table, self.offset))
        if self.subq_vecs is not None:
            self.subq_vecs = self.subq_vecs.to(device)
        return self

    def hop_rewards(self, plan_rows: torch.Tensor, rel_paths: torch.Tensor, lam: float) -> torch.Tensor:
        """plan_rows [B] (-1 = no plan), rel_paths [B, T] relation ids taken -> [B, T] rewards λ·cos(r_g, r_h)."""
        T = rel_paths.shape[1]
        guide = self.guide_vecs[plan_rows.clamp(min=0)][:, :T]                  # [B, T, d]
        cos = (guide * self.rel_table[rel_paths]).sum(-1)
        if self.center:
            off = self.offset[plan_rows.clamp(min=0)][:, :T]
            cos = (cos - off) * (rel_paths < self.num_real)  # NO_OP / PAD stay at 0
        return cos * lam * (plan_rows >= 0)[:, None] * (guide.abs().sum(-1) > 0)
