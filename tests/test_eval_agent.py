"""CPU unit tests for scripts/eval_agent.py (plan T2) and scripts/planner_stats.py (plan T4)."""
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import torch

from kgqa.agent.env import KGEnv
from kgqa.agent.policy import PolicyNet
from kgqa.agent.trainer import save_checkpoint
from kgqa.data.kg import KnowledgeGraph, write_triples
from kgqa.data.qa import QAExample, save_qa

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIR / f"{name}.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class DummyTokenEncoder:
    """Deterministic frozen encoder for CPU tests (avoids downloading multilingual-e5-small)."""

    def __init__(self, dim: int = 16):
        self.dim = dim

    def encode_tokens(self, texts: list[str], kind: str = "query", batch_size: int = 256, max_length: int = 64):
        seq_len = 5
        toks = torch.zeros(len(texts), seq_len, self.dim, dtype=torch.float32)
        mask = torch.zeros(len(texts), seq_len, dtype=torch.bool)
        for i, text in enumerate(texts):
            gen = torch.Generator().manual_seed(abs(hash(text)) % (2**31))
            toks[i] = torch.randn(seq_len, self.dim, generator=gen)
            mask[i, :3] = True
        return toks, mask


TRIPLES = [
    ("a", "r1", "b"),
    ("a", "r2", "c"),
    ("b", "r3", "d"),
    ("b", "r3", "e"),
    ("c", "r3", "f"),
]


def _setup_toy_dataset(base_dir: Path, name: str, examples: list[QAExample], split: str = "test"):
    ds_dir = base_dir / "processed" / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    write_triples(TRIPLES, ds_dir / "kb.tsv")
    save_qa(examples, ds_dir / f"{split}.jsonl")
    return ds_dir


def _make_checkpoint(tmp_path: Path, train_dataset: str, method: str, seed: int, cfg_extra: dict | None = None):
    kg = KnowledgeGraph(TRIPLES, add_inverse=True)
    env = KGEnv(kg, max_hops=2, max_actions=16)
    policy = PolicyNet(
        env.num_entities,
        env.num_relations,
        env.pad_ent,
        env.pad_rel,
        env.start_rel,
        max_hops=2,
        q_dim=16,
        entity_dim=24,
        relation_dim=24,
        history_dim=24,
        hidden_dim=32,
        legat_dim=24,
    )
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(enabled=False)
    cfg = {
        "dataset": train_dataset,
        "method": method,
        "max_hops": 2,
        "max_actions": 16,
        "beam_size": 8,
        "history_dim": 24,
        "hidden_dim": 32,
        "use_kge_init": False,
        "use_soft_reward": False,
        "use_planner_reward": False,
    }
    if cfg_extra:
        cfg.update(cfg_extra)
    ckpt_path = tmp_path / "outputs" / "agent" / train_dataset / method / f"seed{seed}" / "best.pt"
    save_checkpoint(
        ckpt_path,
        policy=policy,
        optimizer=opt,
        scaler=scaler,
        baseline=0.0,
        global_step=10,
        epoch=1,
        best_dev_hits1=0.75,
        kg=kg,
        cfg=cfg,
    )
    return ckpt_path


def test_eval_agent_writes_predictions_and_results_csv(tmp_path):
    eval_agent = _load_script("eval_agent")
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    examples = [
        QAExample(id="q1", question="Who is r1 of a?", topic_entity="a", answers=["b"], hops=1),
        QAExample(id="q2", question="Who is r3 of r1 of a?", topic_entity="a", answers=["d", "e"], hops=2),
        QAExample(id="q3", question="Unknown topic zzz?", topic_entity="zzz", answers=["d"], hops=2),
    ]
    _setup_toy_dataset(data_dir, "pq-mix", examples, split="test")
    ckpt = _make_checkpoint(
        tmp_path,
        train_dataset="pq-mix",
        method="rl+pp",
        seed=1,
        cfg_extra={"use_planner_reward": True, "lambda_decay": 0},
    )

    res = eval_agent.eval_checkpoint(
        ckpt=ckpt,
        dataset="pq-mix",
        method="rl+pp",
        seed=1,
        split="test",
        encoder=DummyTokenEncoder(dim=16),
        data_dir=data_dir,
        output_dir=out_dir,
        device="cpu",
    )

    pred_path = out_dir / "agent" / "pq-mix" / "rl+pp" / "seed1" / "predictions_test_pq-mix.jsonl"
    assert res["predictions_path"] == pred_path
    assert pred_path.exists()
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 3
    for r in rows:
        assert set(r.keys()) == {"id", "ranked", "predicted", "best_path", "best_score"}
    # Unknown topic entity q3 gets an empty prediction without crashing
    q3 = next(r for r in rows if r["id"] == "q3")
    assert q3["ranked"] == [] and q3["predicted"] == []

    # Verify results.csv rows (all + 1hop + 2hop) and notes format per section 2.3
    csv_path = out_dir / "results.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    subsets = {r["subset"] for r in csv_rows}
    assert subsets == {"all", "1hop", "2hop"}
    for r in csv_rows:
        assert r["method"] == "rl+pp"
        assert r["dataset"] == "pq-mix"
        assert r["split"] == "test"
        tokens = dict(kv.split("=", 1) for kv in r["notes"].split())
        assert tokens["seed"] == "1"
        assert tokens["kge"] == "0"
        assert tokens["train"] == "pq-mix"
        assert float(tokens["ms_per_q"]) >= 0.0
        assert tokens["lambda_decay"] == "0"


def test_eval_agent_cross_dataset_and_vi_fallback(tmp_path):
    """metaqa-30k checkpoint evaluated zero-shot on metaqa-1hop-vi stored under outputs/processed_vi/."""
    eval_agent = _load_script("eval_agent")
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    vi_dir = out_dir / "processed_vi" / "metaqa-1hop-vi"
    vi_dir.mkdir(parents=True, exist_ok=True)
    write_triples(TRIPLES, vi_dir / "kb.tsv")
    save_qa(
        [QAExample(id="m1", question="Ai là r1 của a?", topic_entity="a", answers=["b"], hops=1)],
        vi_dir / "test.jsonl",
    )

    ckpt = _make_checkpoint(tmp_path, train_dataset="metaqa-30k", method="rl-only", seed=0)
    res = eval_agent.eval_checkpoint(
        ckpt=ckpt,
        dataset="metaqa-1hop-vi",
        method="rl-only-vi",
        seed=0,
        split="test",
        encoder=DummyTokenEncoder(dim=16),
        data_dir=data_dir,
        output_dir=out_dir,
        device="cpu",
    )

    expected_pred = out_dir / "agent" / "metaqa-30k" / "rl-only-vi" / "seed0" / "predictions_test_metaqa-1hop-vi.jsonl"
    assert res["predictions_path"] == expected_pred
    assert expected_pred.exists()
    assert "train=metaqa-30k" in res["notes"]
    assert "seed=0" in res["notes"]
    assert "ms_per_q=" in res["notes"]


def test_eval_agent_rejects_mismatched_kg(tmp_path):
    eval_agent = _load_script("eval_agent")
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    ds_dir = data_dir / "processed" / "other-kg"
    ds_dir.mkdir(parents=True, exist_ok=True)
    write_triples([("x", "rx", "y")], ds_dir / "kb.tsv")
    save_qa([QAExample(id="o1", question="q", topic_entity="x", answers=["y"], hops=1)], ds_dir / "test.jsonl")

    ckpt = _make_checkpoint(tmp_path, train_dataset="pq-mix", method="rl-only", seed=0)
    with pytest.raises(ValueError, match="different KG"):
        eval_agent.eval_checkpoint(
            ckpt=ckpt,
            dataset="other-kg",
            method="rl-only",
            seed=0,
            encoder=DummyTokenEncoder(dim=16),
            data_dir=data_dir,
            output_dir=out_dir,
            device="cpu",
        )


def test_planner_stats_en_vi_alignment(tmp_path):
    planner_stats = _load_script("planner_stats")
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "outputs"

    en_examples = [
        QAExample(id="1", question="r1 of a", topic_entity="a", answers=["b"], hops=1, gold_path=["r1"]),
        QAExample(id="2", question="r3 of r1 of a", topic_entity="a", answers=["d", "e"], hops=2, gold_path=["r1", "r3"]),
        QAExample(id="3", question="extra en only", topic_entity="a", answers=["c"], hops=1, gold_path=["r2"]),
    ]
    vi_examples = [
        QAExample(id="1", question="r1 của a", topic_entity="a", answers=["b"], hops=1),
        QAExample(id="2", question="r3 của r1 của a", topic_entity="a", answers=["d", "e"], hops=2),
    ]
    _setup_toy_dataset(data_dir, "metaqa-2hop", en_examples, split="test")
    _setup_toy_dataset(data_dir, "metaqa-2hop-vi", vi_examples, split="test")

    en_plan_dir = out_dir / "planner" / "metaqa-2hop"
    vi_plan_dir = out_dir / "planner" / "metaqa-2hop-vi"
    en_plan_dir.mkdir(parents=True, exist_ok=True)
    vi_plan_dir.mkdir(parents=True, exist_ok=True)

    en_rows = [
        {"id": "1", "subquestions": ["sq1"], "relations": ["r1"], "scores": [0.9], "retries": 0, "valid": True, "problems": []},
        {"id": "2", "subquestions": ["sq1", "sq2"], "relations": ["r1", "r3"], "scores": [0.9, 0.8], "retries": 1, "valid": True, "problems": []},
        {"id": "3", "subquestions": ["sq1"], "relations": ["r2"], "scores": [0.9], "retries": 0, "valid": True, "problems": []},
    ]
    vi_rows = [
        {"id": "1", "subquestions": ["sq1"], "relations": ["r1"], "scores": [0.9], "retries": 0, "valid": True, "problems": []},
        {"id": "2", "subquestions": ["sq1"], "relations": ["r2"], "scores": [0.5], "retries": 2, "valid": False, "problems": ["expected 2 hops, got 1"]},
    ]
    (en_plan_dir / "subq_test.jsonl").write_text("\n".join(json.dumps(r) for r in en_rows) + "\n", encoding="utf-8")
    (vi_plan_dir / "subq_test.jsonl").write_text("\n".join(json.dumps(r) for r in vi_rows) + "\n", encoding="utf-8")

    md_path = out_dir / "planner" / "stats.md"
    json_path = out_dir / "planner" / "stats.json"
    results, md = planner_stats.run_stats(
        datasets=["metaqa-2hop", "metaqa-2hop-vi"],
        split="test",
        align_pairs=True,
        data_dir=data_dir,
        output_dir=out_dir,
        out_md=md_path,
        out_json=json_path,
    )
    by_ds = dict(results)
    # Aligned to shared IDs {"1", "2"} -> n == 2 for both EN and VI
    assert by_ds["metaqa-2hop"]["n"] == 2
    assert by_ds["metaqa-2hop"]["valid_rate"] == pytest.approx(1.0)
    assert by_ds["metaqa-2hop"]["hop_match_rate"] == pytest.approx(1.0)
    assert by_ds["metaqa-2hop"]["exact_answer_rate"] == pytest.approx(1.0)
    assert by_ds["metaqa-2hop"]["mean_retries"] == pytest.approx(0.5)
    assert by_ds["metaqa-2hop"]["gold_path_match_rate"] == pytest.approx(1.0)

    assert by_ds["metaqa-2hop-vi"]["n"] == 2
    assert by_ds["metaqa-2hop-vi"]["valid_rate"] == pytest.approx(0.5)
    assert by_ds["metaqa-2hop-vi"]["hop_match_rate"] == pytest.approx(0.5)
    assert by_ds["metaqa-2hop-vi"]["exact_answer_rate"] == pytest.approx(0.5)
    assert by_ds["metaqa-2hop-vi"]["mean_retries"] == pytest.approx(1.0)
    assert md_path.exists() and json_path.exists() and "metaqa-2hop-vi" in md
