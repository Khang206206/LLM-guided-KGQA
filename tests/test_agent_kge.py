import pytest
import torch

from kgqa.agent.env import KGEnv
from kgqa.agent.kge_link import SoftReward, init_embeddings_from_conve, load_conve
from kgqa.agent.trainer import train, train_step
from kgqa.config import load_config
from kgqa.data.kg import KnowledgeGraph
from kgqa.data.qa import save_qa
from kgqa.kge import ConvE

from test_agent import CFG, QD, TOY, TOY_Q, FakeTokenEncoder, ex, fresh_policy, toy_batch, toy_setup


def conve_ckpt(kg, path, dim=200, **over):
    torch.manual_seed(0)
    cfg = dict(entity_dim=dim, relation_dim=dim, emb_dropout=0.0, hidden_dropout=0.0, feat_dropout=0.0,
               num_out_channels=4, kernel_size=3)
    model = ConvE(len(kg.entity2id), len(kg.relation2id), **cfg)
    torch.save({"state_dict": model.state_dict(), "config": cfg, "entity2id": over.get("entity2id", kg.entity2id),
                "relation2id": kg.relation2id}, path)
    return model


def test_load_conve_rejects_other_kg(tmp_path):
    kg = KnowledgeGraph(TOY)
    conve_ckpt(kg, tmp_path / "c.pt")
    load_conve(tmp_path / "c.pt", kg)
    with pytest.raises(ValueError, match="entity2id"):
        load_conve(tmp_path / "c.pt", KnowledgeGraph([("x", "r9", "y")]))
    swapped = dict(zip(kg.entity2id, reversed(list(kg.entity2id.values()))))  # same names, different ids
    conve_ckpt(kg, tmp_path / "s.pt", entity2id=swapped)
    with pytest.raises(ValueError, match="entity2id"):
        load_conve(tmp_path / "s.pt", kg)


def test_init_copies_real_rows_only(tmp_path):
    kg, env, *_ = toy_setup()
    conve = conve_ckpt(kg, tmp_path / "c.pt")
    from test_agent import make_policy
    pol = make_policy(env)
    special = pol.relation_emb.weight[env.no_op_rel:].clone()
    init_embeddings_from_conve(pol, conve, kg)
    E, R = env.num_entities, env.num_relations
    assert torch.equal(pol.entity_emb.weight[:E], conve.entity_emb.weight)
    assert torch.equal(pol.relation_emb.weight[:R], conve.relation_emb.weight)
    assert torch.equal(pol.relation_emb.weight[R:], special)               # NO_OP / PAD / START untouched
    assert pol.entity_emb.weight[env.pad_ent].abs().sum() == 0 and pol.relation_emb.weight[env.pad_rel].abs().sum() == 0


def test_init_rejects_dim_mismatch(tmp_path):
    kg, env, *_ = toy_setup()
    conve = conve_ckpt(kg, tmp_path / "c.pt", dim=20)
    from test_agent import make_policy
    with pytest.raises(ValueError, match="dim"):
        init_embeddings_from_conve(make_policy(env), conve, kg)  # policy dim 200 vs ConvE 20


def test_soft_reward_is_max_over_relations(tmp_path):
    kg = KnowledgeGraph(TOY)
    conve = conve_ckpt(kg, tmp_path / "c.pt").eval()
    soft = SoftReward(conve, "cpu")
    topics = torch.tensor([kg.entity2id["s"], kg.entity2id["a"]])
    finals = torch.tensor([kg.entity2id[x] for x in ("c", "d", "e", "s", "b", "a")])
    got = soft(topics, finals, 3)
    R = len(kg.relation2id)
    want = [max(conve.score_triple(torch.tensor([topics[i // 3]]), torch.tensor([r]), finals[i : i + 1]).item() for r in range(R))
            for i in range(6)]
    assert got.shape == (6,) and ((got >= 0) & (got <= 1)).all()
    assert torch.allclose(got, torch.tensor(want), atol=1e-5)


def test_train_step_gives_soft_reward_only_to_misses(tmp_path):
    kg, env, exs, bank = toy_setup()
    conve = conve_ckpt(kg, tmp_path / "c.pt")
    pol, opt, sc = fresh_policy(env)
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    plain, _ = train_step(env, pol, opt, sc, toks, mask, topics, answers, 0.0, CFG, "cpu")
    torch.manual_seed(0)
    soft, _ = train_step(env, pol, opt, sc, toks, mask, topics, answers, 0.0, CFG, "cpu", SoftReward(conve, "cpu"))
    assert soft["reward"] > 0 and soft["reward"] > plain["reward"] - 0.5  # soft rewards are in (0, 1) for misses


def test_train_end_to_end_with_kge(tmp_path):
    ds = tmp_path / "data" / "processed" / "toy"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in TOY), encoding="utf-8")
    save_qa([ex(q, f"{q} s", "s", a, h) for q, a, h in TOY_Q], ds / "train.jsonl")
    save_qa([ex(q, f"{q} s", "s", a, h) for q, a, h in TOY_Q], ds / "dev.jsonl")
    conve_ckpt(KnowledgeGraph(TOY), tmp_path / "conve.pt")
    cfg = dict(CFG, method="rl+test", max_actions=256, history_dim=16, hidden_dim=16, batch_size=4, epochs=1,
               eval_every=1, log_every=1, use_kge_init=True, use_soft_reward=True, kge_ckpt=str(tmp_path / "conve.pt"))
    train(cfg, "toy", seed=0, encoder=FakeTokenEncoder(L=3, D=QD), data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    assert "seed=0 kge=1 train=toy" in (tmp_path / "out" / "results.csv").read_text(encoding="utf-8")


def test_kge_config_flags():
    assert load_config("configs/agent/rl_only.yaml", dataset="pq-mix")["use_kge_init"] is False
    cfg = load_config("configs/agent/pprr.yaml", dataset="pq-mix")
    assert cfg["use_kge_init"] is False and cfg["use_soft_reward"] is False and cfg["kge_ckpt"].endswith("kge/pq-mix/conve.pt")


def test_rl_pp_conve_config_only_changes_the_embedding_init():
    base = load_config("configs/agent/ablation_no_legat.yaml", dataset="pq-mix")
    cfg = load_config("configs/agent/rl_pp_conve.yaml", dataset="pq-mix")
    assert {k for k in cfg if cfg[k] != base[k]} == {"method", "use_kge_init", "kge_ckpt"}
    assert cfg["method"] == "rl+pp+conve"  # own output folder: --resume must not pick up a random-init rl+pp checkpoint
    assert cfg["use_kge_init"] is True and cfg["use_soft_reward"] is False
    assert cfg["kge_ckpt"].endswith("kge/pq-mix/conve-all-triples.pt")


def test_pprr_conve_config_differs_from_rl_pp_conve_only_by_legat():
    main = load_config("configs/agent/rl_pp_conve.yaml", dataset="metaqa-30k")
    cfg = load_config("configs/agent/pprr_conve.yaml", dataset="metaqa-30k")
    assert {k for k in cfg if cfg[k] != main[k]} == {"method", "use_legat"}
    assert cfg["method"] == "pprr-full+conve" and cfg["use_legat"] is True


def test_rl_only_conve_config_adds_only_the_init_to_rl_only_and_drops_only_pp_from_main():
    cfg = load_config("configs/agent/rl_only_conve.yaml", dataset="metaqa-30k")
    base = load_config("configs/agent/rl_only.yaml", dataset="metaqa-30k")
    main = load_config("configs/agent/rl_pp_conve.yaml", dataset="metaqa-30k")
    assert {k for k in cfg if cfg[k] != base[k]} == {"method", "use_kge_init", "kge_ckpt"}
    assert {k for k in cfg if cfg[k] != main[k]} == {"method", "use_planner_reward"}
    assert cfg["method"] == "rl-only+conve" and cfg["use_kge_init"] is True and cfg["use_soft_reward"] is False
