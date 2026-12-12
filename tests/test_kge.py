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
