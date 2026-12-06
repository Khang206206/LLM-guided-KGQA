"""KG-alignment check for LLM plans (paper §3.1, tightened).

The LLM picks one relation per hop from the relations the KG actually offers at that hop, plus a sub-question
for it. A plan is accepted when: it has `hops` steps, every relation is a candidate for its hop, the relation
path reaches at least one entity from the topic entity, and every sub-question matches its relation with
cos >= tau (the paper's check).
"""
from ..data.kg import KnowledgeGraph, relation_to_text
from ..encoders import TextEncoder


def candidate_relations(kg: KnowledgeGraph, topic_entity: str, hops: int, max_frontier: int = 20000) -> list[list[str]]:
    """For k = 1..hops: relations leaving any entity reachable from the topic entity in k-1 hops."""
    if topic_entity not in kg.entity2id:
        return [sorted(kg.relations)] * hops
    frontier, out = {kg.entity2id[topic_entity]}, []
    while len(out) < hops:
        if len(frontier) > max_frontier:  # too wide to matter: every relation is a candidate from here on
            return out + [sorted(kg.relations)] * (hops - len(out))
        edges = [edge for e in frontier for edge in kg.neighbors(e)]
        out.append(sorted({kg.id2relation[r] for r, _ in edges}))
        frontier = {t for _, t in edges}
    return out


def follow_path(kg: KnowledgeGraph, topic_entity: str, path: list[str]) -> set[int]:
    """Entities reached by walking `path` from the topic entity (empty if the path breaks)."""
    frontier = {kg.entity2id[topic_entity]} if topic_entity in kg.entity2id else set()
    for rel in path:
        rid = kg.relation2id.get(rel)
        frontier = {t for e in frontier for r, t in kg.neighbors(e) if r == rid}
    return frontier


def relation_scores(questions: list[str], relations: list[str], encoder: TextEncoder) -> list[float]:
    """cos(sub-question_k, relation_k) for each hop."""
    if not questions:
        return []
    q = encoder.encode(questions, kind="query")
    r = encoder.encode([relation_to_text(x) for x in relations], kind="passage")
    return (q * r).sum(axis=1).tolist()


def check_plan(plan: list[dict], hops: int, candidates: list[list[str]], kg: KnowledgeGraph, topic_entity: str,
               encoder: TextEncoder, tau: float) -> tuple[list[float], list[str]]:
    """Return (cosine per hop, problems). No problems means the plan is accepted."""
    if not plan:
        return [], ["no parsable plan (expected a JSON list of {\"relation\", \"question\"} objects)"]
    problems = [] if len(plan) == hops else [f"expected {hops} hops, got {len(plan)}"]
    for k, step in enumerate(plan[: len(candidates)]):
        if step["relation"] not in candidates[k]:
            problems.append(f'hop {k + 1}: "{step["relation"]}" is not in the candidate list for hop {k + 1}')
    if not problems and not follow_path(kg, topic_entity, [s["relation"] for s in plan]):
        problems.append("this relation path reaches no entity in the knowledge graph")
    scores = relation_scores([s["question"] for s in plan], [s["relation"] for s in plan], encoder)
    problems += [f'hop {k + 1}: the sub-question "{s["question"]}" does not clearly ask about "{s["relation"]}"'
                 for k, (s, cos) in enumerate(zip(plan, scores)) if cos < tau]
    return scores, problems
