import numpy as np

from kgqa.data.kg import KnowledgeGraph
from kgqa.planner import candidate_relations, check_plan, follow_path, parse_plan

KG = KnowledgeGraph([("film_a", "directed_by", "ann"), ("film_b", "directed_by", "ann"),
                     ("film_b", "has_genre", "drama")])


class FakeEncoder:
    """Queries and passages map to the same vector (cos 1) unless `orthogonal`."""

    def __init__(self, orthogonal=False):
        self.orthogonal = orthogonal

    def encode(self, texts, kind="query"):
        v = [1.0, 0.0] if kind == "query" or not self.orthogonal else [0.0, 1.0]
        return np.array([v] * len(texts))


def test_parse_plan():
    reply = 'Sure!\n[{"relation": "directed_by", "question": "Who directed X?"}, {"relation": "has_genre", "question": "Genre?"}]'
    assert parse_plan(reply) == [{"relation": "directed_by", "question": "Who directed X?"},
                                 {"relation": "has_genre", "question": "Genre?"}]
    assert parse_plan("no json here") == []
    assert parse_plan('["just", "strings"]') == []


def test_candidates_follow_kg():
    assert candidate_relations(KG, "film_a", 3) == [
        ["directed_by"], ["directed_by_inv"], ["directed_by", "has_genre"]]
    assert candidate_relations(KG, "unknown", 1) == [sorted(KG.relations)]


def test_follow_path():
    reached = follow_path(KG, "film_a", ["directed_by", "directed_by_inv", "has_genre"])
    assert {KG.id2entity[e] for e in reached} == {"drama"}
    assert follow_path(KG, "film_a", ["has_genre"]) == set()


def test_check_plan():
    cands = candidate_relations(KG, "film_a", 2)
    good = [{"relation": "directed_by", "question": "Who directed film_a?"},
            {"relation": "directed_by_inv", "question": "Which films did they direct?"}]
    scores, problems = check_plan(good, 2, cands, KG, "film_a", FakeEncoder(), tau=0.6)
    assert problems == [] and np.allclose(scores, [1.0, 1.0])

    assert "expected 2 hops, got 1" in check_plan(good[:1], 2, cands, KG, "film_a", FakeEncoder(), 0.6)[1]
    wrong = [good[0], {"relation": "has_genre", "question": "Genre?"}]
    assert any("not in the candidate list" in p for p in check_plan(wrong, 2, cands, KG, "film_a", FakeEncoder(), 0.6)[1])
    _, problems = check_plan(good, 2, cands, KG, "film_a", FakeEncoder(orthogonal=True), 0.6)
    assert len(problems) == 2 and all("does not clearly ask" in p for p in problems)
    assert check_plan([], 2, cands, KG, "film_a", FakeEncoder(), 0.6)[1]


def test_template_consensus():
    from kgqa.data.qa import QAExample
    from kgqa.planner.templates import consensus, fill_subquestions, pick_representatives

    exs = [QAExample(f"q{i}", f"who directed {e}", e, ["x"], 1) for i, e in enumerate(["Kismet", "Heat", "Alien", "Tron"])]
    exs.append(QAExample("q4", "what year is z", "z", ["x"], 1))
    assert len(pick_representatives(exs, 3)) == 3 + 1 and pick_representatives(exs, 3) == pick_representatives(exs, 3)

    def r(i, rels, valid=True, score=0.9):
        return {"id": f"q{i}", "relations": rels, "subquestions": [f"Who directed {exs[i].topic_entity}?"],
                "scores": [score], "valid": valid}
    cons = consensus(exs, [r(0, ["directed_by"]), r(1, ["written_by"], score=0.8), r(2, ["directed_by"]),
                           r(3, ["has_genre"], valid=False), r(4, ["has_year"], valid=False)])
    t = cons["who directed <E>"]
    assert t["relations"] == ["directed_by"] and t["n_valid"] == 3 and t["n_reps"] == 4
    assert t["subquestions"] == ["Who directed <E>?"]
    assert fill_subquestions(t["subquestions"], "Kismet") == ["Who directed Kismet?"]
    assert cons["what year is <E>"]["relations"] is None
