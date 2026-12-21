import json
import zlib

import numpy as np
import pytest
import torch

from kgqa.agent.pp import PPReward
from kgqa.agent.reward import hop_reward, lambda_at
from kgqa.agent.trainer import train, train_step
from kgqa.config import load_config
from kgqa.data.kg import KnowledgeGraph, relation_to_text
from kgqa.data.qa import save_qa

from test_agent import CFG, QD, TOY, TOY_Q, FakeTokenEncoder, ex, fresh_policy, toy_batch, toy_setup


class FakeEncoder(FakeTokenEncoder):
    """Deterministic unit vectors per text, plus the token interface the question bank needs."""

    def encode(self, texts, kind="query", **kw):
        out = []
        for t in texts:
            v = np.random.default_rng(zlib.crc32(t.encode())).normal(size=16).astype(np.float32)
            out.append(v / np.linalg.norm(v))
        return np.stack(out)


def write_plans(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def plan(i, subs, valid=True, rels=None):
    return {"id": i, "subquestions": subs, "relations": rels if rels is not None else ["r1"] * len(subs), "valid": valid}


@pytest.fixture
def setup(tmp_path):
    kg, env, exs, bank = toy_setup()
    rows = [plan("q0", ["who is a of s?"]), plan("q2", ["step one", "step two"]), plan("q3", ["x", "y"], valid=False),
            plan("q4", ["one", "two"], rels=["r1"])]  # q4: sub-question / relation count mismatch -> not usable
    write_plans(tmp_path / "subq.jsonl", rows)
    return kg, env, exs, bank, tmp_path


def test_build_keeps_only_valid_plans(setup):
    kg, env, exs, bank, tmp = setup
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3)
    assert set(pp.row_of) == {"q0", "q2"}
    rows = pp.rows(exs)
    assert [r >= 0 for r in rows.tolist()] == [e.id in {"q0", "q2"} for e in exs]


def test_hop_rewards_match_scalar_hop_reward(setup):
    kg, env, exs, bank, tmp = setup
    enc = FakeEncoder()
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, enc, 3)
    rel_vecs = enc.encode([relation_to_text(r) for r in kg.relations], kind="passage")
    sq = enc.encode(["step one", "step two"], kind="query")
    R = len(kg.relations)
    paths = torch.tensor([[0, 3, R], [5, R, R + 1]])               # relation ids; R = NO_OP, R+1 = PAD
    rows = torch.tensor([pp.row_of["q2"]] * 2)
    got = pp.hop_rewards(rows, paths, lam=0.7)
    for b in range(2):
        for h in range(2):
            c = int(paths[b, h])
            want = hop_reward(sq[h], rel_vecs, c, 0.7) if c < R else 0.0
            assert got[b, h].item() == pytest.approx(want, abs=1e-5)
        assert got[b, 2].item() == 0.0                                # the plan has no third hop


def test_no_plan_means_zero(setup):
    kg, env, exs, bank, tmp = setup
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3)
    assert (pp.hop_rewards(torch.tensor([-1, -1]), torch.tensor([[0, 1, 2], [1, 2, 3]]), 1.0) == 0).all()


def test_cache_reused_and_refreshed(setup):
    kg, env, exs, bank, tmp = setup
    cache = tmp / "vecs.pt"
    enc = FakeEncoder()
    a = PPReward.build(tmp / "subq.jsonl", exs, kg, enc, 3, cache_path=cache)
    assert cache.exists()

    class Boom(FakeEncoder):
        def encode(self, texts, kind="query", **kw):
            if kind == "query":
                raise AssertionError("sub-questions should come from the cache")
            return super().encode(texts, kind)

    b = PPReward.build(tmp / "subq.jsonl", exs, kg, Boom(), 3, cache_path=cache)
    assert torch.allclose(a.guide_vecs, b.guide_vecs)
    write_plans(tmp / "subq.jsonl", [plan("q0", ["who is a of s?"])])   # plans changed -> cache is stale
    c = PPReward.build(tmp / "subq.jsonl", exs, kg, enc, 3, cache_path=cache)
    assert set(c.row_of) == {"q0"} and torch.load(cache)["ids"] == ["q0"]


def test_train_step_adds_hop_reward(setup):
    kg, env, exs, bank, tmp = setup
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3)
    pol, opt, sc = fresh_policy(env)
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    rows = pp.rows(exs)
    stats, base = train_step(env, pol, opt, sc, toks, mask, topics, answers, 0.0, CFG, "cpu", pp=pp, plan_rows=rows, lam=1.0)
    assert stats["hop_reward"] != 0 and 0 <= stats["reward"] <= 1 and np.isfinite(base)
    stats0, _ = train_step(env, pol, opt, sc, toks, mask, topics, answers, 0.0, CFG, "cpu", pp=pp, plan_rows=rows, lam=0.0)
    assert stats0["hop_reward"] == 0


def toy_dataset(tmp_path):
    ds = tmp_path / "data" / "processed" / "toy"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in TOY), encoding="utf-8")
    exs = [ex(q, f"{q} s", "s", a, h) for q, a, h in TOY_Q]
    save_qa(exs, ds / "train.jsonl")
    save_qa(exs, ds / "dev.jsonl")
    write_plans(tmp_path / "subq.jsonl", [plan(e.id, ["first", "second"][: min(e.hops, 2)]) for e in exs])


def test_train_end_to_end_with_pp(tmp_path):
    toy_dataset(tmp_path)
    cfg = dict(CFG, method="rl+pp", max_actions=256, history_dim=16, hidden_dim=16, batch_size=4, epochs=2, eval_every=1,
               log_every=1, use_planner_reward=True, subq_file=str(tmp_path / "subq.jsonl"), lambda_init=1.0,
               lambda_decay=0.0003)
    train(cfg, "toy", seed=0, encoder=FakeEncoder(L=3, D=QD), data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    csv = (tmp_path / "out" / "results.csv").read_text(encoding="utf-8")
    assert "rl+pp" in csv and "lambda_decay=0.0003" in csv and "kge=0" in csv
    assert (tmp_path / "out" / "planner" / "toy" / "subq_vecs.pt").exists()


def test_legat_flag_refused_until_wired(tmp_path):
    toy_dataset(tmp_path)
    cfg = dict(CFG, method="x", max_actions=256, history_dim=16, hidden_dim=16, batch_size=4, epochs=1, use_legat=True)
    with pytest.raises(NotImplementedError):
        train(cfg, "toy", seed=0, encoder=FakeEncoder(L=3, D=QD), data_dir=tmp_path / "data", output_dir=tmp_path / "out")


def test_method_names_and_flags():
    want = {"rl_only": ("rl-only", False, False), "ablation_no_legat": ("rl+pp", True, False),
            "ablation_no_pp": ("rl+legat", False, True), "pprr": ("pprr-full", True, True)}
    for name, (method, pp, legat) in want.items():
        cfg = load_config(f"configs/agent/{name}.yaml", dataset="pq-mix")
        assert (cfg["method"], cfg["use_planner_reward"], cfg["use_legat"]) == (method, pp, legat)
        assert cfg["max_actions"] == 256 and cfg["use_kge_init"] is False and cfg["subq_file"].endswith("planner/pq-mix/subq_train.jsonl")


def test_lambda_formula():
    assert lambda_at(0) == 1.0 and lambda_at(10 / 0.0003, decay=0.0003) == pytest.approx(1 / 11)


def test_centered_reward_makes_noop_and_average_relation_equal(setup):
    kg, env, exs, bank, tmp = setup
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3, center=True)
    R = len(kg.relations)
    row = torch.tensor([pp.row_of["q2"]])
    every = torch.stack([pp.hop_rewards(row, torch.tensor([[r, R, R]]), 1.0)[0, 0] for r in range(R)])
    assert every.mean().abs() < 1e-5                                   # a random relation is worth 0 on average
    assert pp.hop_rewards(row, torch.tensor([[R, R, R]]), 1.0).abs().sum() == 0   # NO_OP is worth exactly 0


def test_plan_guide_uses_planner_relation(setup):
    kg, env, exs, bank, tmp = setup
    write_plans(tmp / "subq.jsonl", [plan("q2", ["a", "b"], rels=["r1", "r3"])])
    pp = PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3, guide="plan")
    enc = FakeEncoder()
    rv = enc.encode([relation_to_text(r) for r in kg.relations], kind="passage")
    r = kg.relation2id
    row = torch.tensor([pp.row_of["q2"]])
    got = pp.hop_rewards(row, torch.tensor([[r["r1"], r["r2"], r["r3"]]]), 1.0)[0]
    assert got[0].item() == pytest.approx(1.0, abs=1e-5)                      # chose the plan's relation: cos = 1
    assert got[1].item() == pytest.approx(float(rv[r["r3"]] @ rv[r["r2"]]), abs=1e-5)
    assert got[2].item() == 0.0                                               # no third hop in the plan
    with pytest.raises(ValueError):
        PPReward.build(tmp / "subq.jsonl", exs, kg, FakeEncoder(), 3, guide="x")
