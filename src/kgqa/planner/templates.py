"""Template-level planning for MetaQA.

MetaQA questions are generated from ~500 templates, so asking the LLM about every question is wasteful (and
less reliable than a vote). We plan a few representative questions per template, keep the valid plans, and
give every question of the template the most common relation sequence. Sub-questions are stored with the
topic entity replaced by <E> and filled back in per question.
"""
import random
from collections import Counter, defaultdict

from kgqa.data.qa import QAExample, question_template


def pick_representatives(examples: list[QAExample], per_template: int, seed: int = 42) -> list[QAExample]:
    """Up to `per_template` questions of every template, chosen deterministically."""
    groups: dict[str, list[QAExample]] = defaultdict(list)
    for ex in examples:
        groups[question_template(ex)].append(ex)
    picked = []
    for t in sorted(groups):
        picked += random.Random(f"{seed}-{t}").sample(groups[t], min(per_template, len(groups[t])))
    return picked


def consensus(examples: list[QAExample], rep_rows: list[dict]) -> dict[str, dict]:
    """template -> {"relations", "subquestions" (with <E>), "votes", "n_reps", "n_valid"}; relations is None if no
    representative got a valid plan. Winner = most votes, ties -> higher mean cosine, then relation order."""
    by_id = {ex.id: ex for ex in examples}
    reps: dict[str, list[dict]] = defaultdict(list)
    for r in rep_rows:
        reps[question_template(by_id[r["id"]])].append(r)
    out = {}
    for t, rows in reps.items():
        valid = [r for r in rows if r["valid"]]
        votes = Counter(tuple(r["relations"]) for r in valid)
        info = {"relations": None, "subquestions": None, "n_reps": len(rows), "n_valid": len(valid),
                "votes": {" > ".join(k): v for k, v in votes.most_common()}}
        if votes:
            def mean_score(rel):
                s = [sum(r["scores"]) / max(len(r["scores"]), 1) for r in valid if tuple(r["relations"]) == rel]
                return sum(s) / len(s)
            best = min(votes, key=lambda rel: (-votes[rel], -mean_score(rel), rel))
            src = next(r for r in valid if tuple(r["relations"]) == best)
            entity = by_id[src["id"]].topic_entity
            info["relations"] = list(best)
            info["subquestions"] = [q.replace(entity, "<E>") for q in src["subquestions"]]
        out[t] = info
    return out


def fill_subquestions(subquestions: list[str], topic_entity: str) -> list[str]:
    return [q.replace("<E>", topic_entity) for q in subquestions]
