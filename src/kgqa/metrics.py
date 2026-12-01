"""Standard KGQA metrics. Predictions are ranked entity lists; answers are gold sets."""
from collections.abc import Iterable, Sequence


def hits_at_1(ranked: Sequence[str], answers: Iterable[str]) -> float:
    return float(bool(ranked) and ranked[0] in set(answers))


def f1(predicted: Iterable[str], answers: Iterable[str]) -> float:
    p, a = set(predicted), set(answers)
    if not p or not a:
        return float(p == a)
    tp = len(p & a)
    if tp == 0:
        return 0.0
    precision, recall = tp / len(p), tp / len(a)
    return 2 * precision * recall / (precision + recall)


def evaluate(predictions: dict[str, list[str]], gold: dict[str, list[str]]) -> dict[str, float]:
    """predictions/gold: question id -> ranked entity list / answer list. Missing ids count as wrong."""
    n = len(gold)
    h1 = sum(hits_at_1(predictions.get(q, []), a) for q, a in gold.items())
    return {"hits@1": h1 / n, "n": n}
