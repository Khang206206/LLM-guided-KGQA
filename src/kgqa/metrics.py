"""Standard KGQA metrics: Hits@1 and answer-set F1, overall and broken down by number of hops.

Entity strings are normalised before matching (lower-case, '_' -> ' ', punctuation stripped), so free-text
LLM answers like "United Kingdom" match KG names like "united_kingdom". Exact KG names are unaffected.
"""
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence

from .data.qa import QAExample


def normalize(entity: str) -> str:
    s = unicodedata.normalize("NFKC", str(entity)).lower().replace("_", " ")
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def hits_at_1(ranked: Sequence[str], answers: Iterable[str]) -> float:
    return float(bool(ranked) and normalize(ranked[0]) in {normalize(a) for a in answers})


def f1(predicted: Iterable[str], answers: Iterable[str]) -> float:
    p, a = {normalize(x) for x in predicted}, {normalize(x) for x in answers}
    if not p or not a:
        return float(p == a)
    tp = len(p & a)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(a)
    return 2 * precision * recall / (precision + recall)


def evaluate(predictions: dict[str, dict], examples: list[QAExample]) -> dict:
    """predictions: id -> {"ranked": [...], "predicted": [...] (optional answer set for F1; default ranked[:1])}.

    Questions without a prediction count as wrong. Returns overall scores plus a per-hop breakdown.
    """
    buckets: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for ex in examples:
        pred = predictions.get(ex.id, {})
        ranked = pred.get("ranked", [])
        predicted = pred.get("predicted", ranked[:1])
        scores = (hits_at_1(ranked, ex.answers), f1(predicted, ex.answers))
        buckets["all"].append(scores)
        buckets[f"{ex.hops}hop"].append(scores)

    def summarize(rows):
        return {"hits@1": sum(h for h, _ in rows) / len(rows), "f1": sum(f for _, f in rows) / len(rows), "n": len(rows)}

    out = summarize(buckets.pop("all"))
    out["coverage"] = sum(ex.id in predictions for ex in examples) / len(examples)
    if len(buckets) > 1:
        out["by_hop"] = {k: summarize(v) for k, v in sorted(buckets.items())}
    return out
