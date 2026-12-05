import csv

from kgqa.baselines.llm_only import parse_answers, to_predictions
from kgqa.data.qa import QAExample
from kgqa.metrics import evaluate, f1, hits_at_1, normalize
from kgqa.results import log_result


def _ex(id, answers, hops):
    return QAExample(id=id, question="q", topic_entity="t", answers=answers, hops=hops)


def test_normalize_matches_kg_names_and_free_text():
    assert normalize("united_kingdom") == normalize("United Kingdom") == "united kingdom"
    assert hits_at_1(["United Kingdom"], ["united_kingdom"]) == 1.0
    assert f1(["Top Hat", "kitty foyle"], ["Top Hat", "Kitty Foyle", "Swing Time"]) == 0.8


def test_evaluate_overall_f1_and_by_hop():
    examples = [_ex("a", ["x"], 1), _ex("b", ["y", "z"], 2), _ex("c", ["w"], 2)]
    preds = {
        "a": {"ranked": ["x"]},                          # correct, F1 on top-1
        "b": {"ranked": ["y", "q"], "predicted": ["y"]},  # hit, F1 = 2/3
    }                                                   # "c" missing -> wrong
    m = evaluate(preds, examples)
    assert m["n"] == 3 and abs(m["hits@1"] - 2 / 3) < 1e-9
    assert abs(m["f1"] - (1 + 2 / 3 + 0) / 3) < 1e-9
    assert abs(m["coverage"] - 2 / 3) < 1e-9
    assert m["by_hop"]["1hop"]["hits@1"] == 1.0 and m["by_hop"]["2hop"]["hits@1"] == 0.5


def test_evaluate_single_hop_dataset_has_no_breakdown():
    assert "by_hop" not in evaluate({}, [_ex("a", ["x"], 3)])


def test_log_result_writes_overall_and_per_hop_rows(tmp_path):
    m = evaluate({"a": {"ranked": ["x"]}}, [_ex("a", ["x"], 1), _ex("b", ["y"], 2)])
    path = log_result("m", "pq-mix", "test", m, path=tmp_path / "r.csv")
    log_result("m", "pq-mix", "test", m, path=path)  # append, header written once
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    assert [r["subset"] for r in rows] == ["all", "1hop", "2hop"] * 2
    assert rows[0]["hits@1"] == "0.5"


def test_parse_answers():
    assert parse_answers('["Top Hat", "Kitty Foyle", "Top Hat"]') == ["Top Hat", "Kitty Foyle"]
    assert parse_answers("Answer: [\"English\"]") == ["English"]
    assert parse_answers("English, French and German") == ["English", "French", "German"]
    assert parse_answers("") == []


def test_to_predictions_format():
    (p,) = to_predictions([_ex("a", ["x"], 1)], ['["x", "y"]'])
    assert p["id"] == "a" and p["ranked"] == ["x", "y"] and p["predicted"] == ["x", "y"] and p["raw"]
