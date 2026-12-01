import importlib.util
from pathlib import Path

from kgqa.data.kg import KnowledgeGraph, relation_to_text
from kgqa.metrics import evaluate, f1, hits_at_1

ROOT = Path(__file__).resolve().parents[1]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_pathquestion_line_parsing():
    pq = _load_script("prepare_pathquestion")
    line = ("which nationality is a 's couple ?\tunited_kingdom(united_kingdom/uk/)\t"
            "a#spouse#b#nationality#united_kingdom#<end>#united_kingdom")
    ex = pq.parse_line(line, "x")
    assert ex.topic_entity == "a"
    assert ex.gold_path == ["spouse", "nationality"] and ex.hops == 2
    assert ex.answers == ["united_kingdom", "uk"]


def test_metaqa_line_parsing(tmp_path):
    mq = _load_script("prepare_metaqa")
    f = tmp_path / "qa.txt"
    f.write_text("what movies are about [ginger rogers]\tTop Hat|Kitty Foyle\n", encoding="utf-8")
    (ex,) = mq.read_split(f, 1, "m")
    assert ex.topic_entity == "ginger rogers"
    assert ex.question == "what movies are about ginger rogers"
    assert ex.answers == ["Top Hat", "Kitty Foyle"]


def test_kg_inverse_edges_and_dedup():
    kg = KnowledgeGraph([("a", "r", "b"), ("a", "r", "b")], add_inverse=True)
    a, b = kg.entity2id["a"], kg.entity2id["b"]
    assert kg.num_triples == 2
    assert kg.neighbors(b) == [(kg.relation2id["r_inv"], a)]


def test_relation_to_text():
    assert relation_to_text("__people__person__place_of_birth") == "people person place of birth"
    assert relation_to_text("starred_actors_inv") == "inverse of starred actors"


def test_metrics():
    assert hits_at_1(["x", "y"], ["x"]) == 1.0
    assert hits_at_1([], ["x"]) == 0.0
    assert f1(["x", "y"], ["x"]) == 2 / 3
    assert evaluate({"q1": ["x"]}, {"q1": ["x"], "q2": ["y"]})["hits@1"] == 0.5


def test_config_override_reaches_inherited_interpolation():
    from kgqa.config import load_config

    cfg = load_config("configs/agent/ablation_no_pp.yaml", dataset="pq-mix")
    assert cfg["use_planner_reward"] is False and cfg["use_legat"] is True
    assert "/kge/pq-mix/" in cfg["kge_ckpt"] and "/processed/pq-mix/" in cfg["subq_file"]
