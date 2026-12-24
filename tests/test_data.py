import importlib.util
from pathlib import Path

from kgqa.data.kg import KnowledgeGraph, relation_to_text
from kgqa.metrics import f1, hits_at_1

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


def test_config_override_reaches_inherited_interpolation():
    from kgqa.config import load_config

    cfg = load_config("configs/agent/ablation_no_pp.yaml", dataset="pq-mix")
    assert cfg["use_planner_reward"] is False and cfg["use_legat"] is True
    assert "/kge/pq-mix/" in cfg["kge_ckpt"] and "/planner/pq-mix/" in cfg["subq_file"]


def test_lambda_decay_config_and_schedule():
    from kgqa.agent.reward import lambda_at
    from kgqa.config import load_config

    cfg = load_config("configs/agent/ablation_no_legat.yaml")  # inherits from pprr.yaml
    assert "lambda_hop" not in cfg and cfg["lambda_init"] == 1.0 and cfg["lambda_decay"] == 0  # 0 was picked on pq-mix dev
    assert lambda_at(0, cfg["lambda_init"], cfg["lambda_decay"]) == 1.0
    assert abs(lambda_at(10_000, 1.0, 0.0003) - 0.25) < 1e-9  # 1 / (1 + 3)
    assert lambda_at(10_000, 0.5, 0.0) == 0.5  # decay 0 -> constant


def test_metaqa_template_sampling():
    import random

    from kgqa.data.qa import QAExample

    sm = _load_script("sample_metaqa")
    # allocation: hits the budget exactly, never exceeds a template's size, keeps rare templates whole
    sizes = {"a": 1000, "b": 600, "c": 30, "d": 3}
    quota = sm.allocate(sizes, budget=500, floor=10)
    assert sum(quota.values()) == 500 and quota["d"] == 3 and quota["c"] >= 10
    assert all(quota[t] <= sizes[t] for t in sizes)
    assert quota["a"] > quota["b"]  # the rest is shared proportionally
    assert sm.allocate(sizes, 500, 10) == quota  # deterministic
    for bad in (dict(budget=2000, floor=10), dict(budget=20, floor=50)):
        try:
            sm.allocate(sizes, **bad)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass

    # sampling: right count, original order, no duplicates, every template represented, same seed -> same result
    exs = [QAExample(id=f"x-{i}", question=f"who directed {e}" if i % 3 else f"what year is {e}", topic_entity=e,
                     answers=["a"], hops=1) for i, e in enumerate(f"film{i}" for i in range(300))]
    picked = sm.sample_train(exs, 120, 5, random.Random(1))
    ids = [e.id for e in picked]
    assert len(picked) == 120 and len(set(ids)) == 120
    assert ids == sorted(ids, key=lambda s: int(s.split("-")[1]))
    assert {sm.template_of(e) for e in picked} == {"who directed <E>", "what year is <E>"}
    assert [e.id for e in sm.sample_train(exs, 120, 5, random.Random(1))] == ids
