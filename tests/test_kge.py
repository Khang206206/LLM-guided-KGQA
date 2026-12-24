import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from kgqa.data.kg import INV_SUFFIX, KnowledgeGraph
from kgqa.kge import split_triples


def test_split_triples_keeps_inverse_same_side_and_matches_kg_ids():
    raw = [(f"e{i}", f"r{i % 2}", f"e{i + 1}") for i in range(20)]
    kg = KnowledgeGraph(raw, add_inverse=True)
    train, valid, test = split_triples(raw, kg, seed=42)

    assert len(train) == 36  # 18 raw * 2
    assert len(valid) == 2   # 1 raw * 2
    assert len(test) == 2    # 1 raw * 2

    # Every forward triple (h, r, t) must have its inverse (t, r_inv, h) in the exact same split.
    for split in (train, valid, test):
        split_set = set(split)
        for h_id, r_id, t_id in split:
            r_name = kg.id2relation[r_id]
            inv_name = r_name[: -len(INV_SUFFIX)] if r_name.endswith(INV_SUFFIX) else r_name + INV_SUFFIX
            assert (t_id, kg.relation2id[inv_name], h_id) in split_set


def test_conve_forward_and_filtered_eval_cpu():
    torch = pytest.importorskip("torch")
    from kgqa.kge import ConvE, build_true_tails, evaluate_filtered

    raw = [("a", "r1", "b"), ("b", "r2", "c"), ("a", "r2", "c")]
    kg = KnowledgeGraph(raw, add_inverse=True)
    triples = [(kg.entity2id[h], kg.relation2id[r], kg.entity2id[t]) for h, r, t in raw]

    model = ConvE(
        num_entities=len(kg.entity2id),
        num_relations=len(kg.relation2id),
        entity_dim=20,
        relation_dim=20,
        num_out_channels=4,
        kernel_size=3,
    )
    h = torch.tensor([t[0] for t in triples], dtype=torch.long)
    r = torch.tensor([t[1] for t in triples], dtype=torch.long)
    t = torch.tensor([t[2] for t in triples], dtype=torch.long)

    logits = model(h, r)
    assert logits.shape == (3, len(kg.entity2id))

    probs = model.score_triple(h, r, t)
    assert probs.shape == (3,)
    assert torch.all((probs >= 0.0) & (probs <= 1.0))

    metrics = evaluate_filtered(model, triples, build_true_tails(triples), torch.device("cpu"))
    assert 0.0 <= metrics["mrr"] <= 1.0
    assert 0.0 <= metrics["hits@1"] <= 1.0


def _tiny_conve():
    pytest.importorskip("torch")
    from kgqa.kge import ConvE

    return ConvE(num_entities=4, num_relations=2, entity_dim=20, relation_dim=20, num_out_channels=4)


def test_eval_ranks_ties_by_their_mean_and_rejects_nan():
    model = _tiny_conve()
    import torch
    from kgqa.kge import evaluate_filtered

    model.forward = lambda h, r: torch.zeros(len(h), 4)  # all 4 entities tied -> mean rank 2.5
    assert evaluate_filtered(model, [(0, 0, 1)], {}, torch.device("cpu"))["mrr"] == pytest.approx(1 / 2.5)
    model.forward = lambda h, r: torch.full((len(h), 4), float("nan"))
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_filtered(model, [(0, 0, 1)], {}, torch.device("cpu"))


def test_score_triple_is_deterministic_in_training_mode():
    model = _tiny_conve()
    import torch

    model.train()
    idx = torch.tensor([0, 1])
    before = model.bn0.running_mean.clone()
    assert torch.equal(model.score_triple(idx, idx, idx), model.score_triple(idx, idx, idx))
    assert torch.equal(model.bn0.running_mean, before)
    assert model.training


def test_train_kge_resumes_and_skips_finished(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_kge", root / "scripts" / "train_kge.py")
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    ds = tmp_path / "data" / "processed" / "toy"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"e{i}\tr{i % 2}\te{i + 1}\n" for i in range(40)), encoding="utf-8")
    monkeypatch.setattr(tk, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tk, "OUTPUT_DIR", tmp_path / "out")
    args = argparse.Namespace(config=str(root / "configs/kge/conve.yaml"), dataset="toy", epochs=1,
                              eval_every=1, patience=5, seed=42)
    out = tmp_path / "out" / "kge" / "toy"

    tk.main(args)
    assert torch.load(out / "conve.pt", weights_only=False)["epoch"] == 1
    (out / "metrics.json").unlink()  # pretend the session died before the run finished
    capsys.readouterr()
    args.epochs = 2
    tk.main(args)
    assert "resumed" in capsys.readouterr().out
    tk.main(args)
    assert "skip" in capsys.readouterr().out


def test_train_kge_applies_per_dataset_overrides(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_kge", root / "scripts" / "train_kge.py")
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    ds = tmp_path / "data" / "processed" / "pq-mix"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"e{i}\tr{i % 2}\te{i + 1}\n" for i in range(40)), encoding="utf-8")
    monkeypatch.setattr(tk, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tk, "OUTPUT_DIR", tmp_path / "out")
    tk.main(argparse.Namespace(config=str(root / "configs/kge/conve.yaml"), dataset="pq-mix", epochs=1,
                               eval_every=1, patience=None, seed=42))
    cfg = torch.load(tmp_path / "out" / "kge" / "pq-mix" / "conve.pt", weights_only=False)["config"]
    assert (cfg["batch_size"], cfg["patience"]) == (128, 40)
    assert "datasets" not in cfg


def test_train_kge_all_triples_leaves_no_entity_out_and_keeps_the_split_checkpoint(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("train_kge", root / "scripts" / "train_kge.py")
    tk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk)
    ds = tmp_path / "data" / "processed" / "pq-mix"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"a{i}\tr{i % 2}\tb{i}\n" for i in range(40)), encoding="utf-8")
    monkeypatch.setattr(tk, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(tk, "OUTPUT_DIR", tmp_path / "out")
    seen = []

    class Spy(tk.OneToNDataset):
        def __init__(self, hr_to_tails, *a):
            seen.append({e for (h, _), tails in hr_to_tails.items() for e in (h, *tails)})
            super().__init__(hr_to_tails, *a)

    monkeypatch.setattr(tk, "OneToNDataset", Spy)
    out = tmp_path / "out" / "kge" / "pq-mix"
    base = dict(config=str(root / "configs/kge/conve.yaml"), dataset="pq-mix", eval_every=1, patience=None, seed=42)

    tk.main(argparse.Namespace(**base, epochs=1))
    split_ckpt = (out / "conve.pt").read_bytes()
    tk.main(argparse.Namespace(**base, epochs=3, all_triples=True))
    assert len(seen[0]) < 80 and len(seen[1]) == 80
    assert (out / "conve.pt").read_bytes() == split_ckpt

    ck = torch.load(out / "conve-all-triples.pt", weights_only=False)
    assert ck["epoch"] == 3 and ck["all_triples"] is True  # fixed length: nothing is held out to stop on
    report = json.loads((out / "metrics-all-triples.json").read_text(encoding="utf-8"))
    assert "train_fit" in report and not {"valid", "test"} & set(report)  # seen triples are not a link-prediction score
    capsys.readouterr()
    tk.main(argparse.Namespace(**base, epochs=3, all_triples=True))
    assert "skip" in capsys.readouterr().out


def test_all_triples_epochs_come_from_the_dataset_config():
    from kgqa.config import load_config

    datasets = load_config("configs/kge/conve.yaml")["datasets"]
    assert {k: v["all_triples_epochs"] for k, v in datasets.items()} == {"pq-mix": 170, "pql-mix": 120, "metaqa-30k": 85}
