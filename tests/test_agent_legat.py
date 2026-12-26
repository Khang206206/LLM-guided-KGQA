"""LEGAT wired into the agent: policy, rollouts, beam search, lookahead loss, training loop and evaluation script."""
import torch
import pytest

import kgqa.agent.trainer as trainer
from kgqa.agent.legat import LEGAT, lookahead_targets
from kgqa.agent.pp import PPReward
from kgqa.agent.rollout import beam_search, sample_rollouts
from kgqa.agent.trainer import lookahead_supervision, train, train_step

from test_agent import CFG, QD, make_policy, toy_batch, toy_setup
from test_agent_pp import FakeEncoder, plan, toy_dataset, write_plans
from test_eval_agent import _load_script

TRAIN_CFG = dict(CFG, max_actions=256, history_dim=16, hidden_dim=16, batch_size=4, epochs=2, eval_every=1, log_every=1,
                 use_legat=True, legat_layers=2, lookahead_loss_weight=0.0)


def pp_cfg(tmp_path, **kw):
    return dict(TRAIN_CFG, method="pprr-full", use_planner_reward=True, subq_file=str(tmp_path / "subq.jsonl"),
                lambda_init=1.0, lambda_decay=0, pp_guide="plan", lookahead_loss_weight=0.1, **kw)


def run_train(tmp_path, cfg, **kw):
    return train(cfg, "toy", seed=0, encoder=FakeEncoder(L=3, D=QD), data_dir=tmp_path / "data",
                 output_dir=tmp_path / "out", **kw)


def shift_graph_state(monkeypatch):
    """Make LEGAT return a very different node state, leaving its edge scores alone."""
    real = LEGAT.forward

    def shifted(self, *a, **kw):
        g, n = real(self, *a, **kw)
        return g + 50 * torch.arange(g.shape[1], dtype=g.dtype).cos(), n
    monkeypatch.setattr(LEGAT, "forward", shifted)


def test_policy_without_legat_is_unchanged():
    _, env, _, _ = toy_setup()
    plain, full = make_policy(env), make_policy(env, legat_layers=2)
    assert not any(k.startswith("legat.") for k in plain.state_dict())
    assert any(k.startswith("legat.") for k in full.state_dict())
    for k, v in plain.state_dict().items():                       # same seed -> same initial weights as before LEGAT
        assert torch.equal(v, full.state_dict()[k]), k


def test_policy_rejects_mismatched_legat_dims():
    _, env, _, _ = toy_setup()
    with pytest.raises(ValueError):
        make_policy(env, legat_layers=1, entity_dim=16, relation_dim=32, legat_dim=32)


def test_rollout_uses_graph_state(monkeypatch):
    kg, env, exs, bank = toy_setup()
    pol = make_policy(env, legat_layers=2).eval()
    toks, mask, topics, _ = toy_batch(kg, bank, exs)

    def run():
        torch.manual_seed(0)
        return sample_rollouts(env, pol, toks, mask, topics, 4, 3, 0.0)
    before = run()
    shift_graph_state(monkeypatch)
    assert not torch.allclose(before.entropies[:, 0], run().entropies[:, 0])


def test_beam_search_uses_graph_state(monkeypatch):
    kg, env, exs, bank = toy_setup()
    pol = make_policy(env, legat_layers=2).eval()
    toks, mask, topics, _ = toy_batch(kg, bank, exs)
    before = [r.best_score for r in beam_search(env, pol, toks, mask, topics, 8, 3)]
    shift_graph_state(monkeypatch)
    after = [r.best_score for r in beam_search(env, pol, toks, mask, topics, 8, 3)]
    assert before != pytest.approx(after)


def test_plan_guide_keeps_subquestion_vectors_on_request(tmp_path):
    kg, _, exs, _ = toy_setup()
    write_plans(tmp_path / "subq.jsonl", [plan("q2", ["step one", "step two"], rels=["r1", "r3"])])
    enc = FakeEncoder()
    build = lambda **kw: PPReward.build(tmp_path / "subq.jsonl", exs, kg, enc, 3, guide="plan", **kw)  # noqa: E731
    plain, full = build(), build(keep_subq=True)
    assert plain.subq_vecs is None
    want = torch.from_numpy(enc.encode(["step one", "step two"]))
    assert torch.allclose(full.subq_vecs[0, :2].float(), want, atol=1e-3)
    assert full.subq_vecs[0, 2].abs().sum() == 0
    assert torch.equal(plain.guide_vecs, full.guide_vecs)


def test_lookahead_supervision_matches_hand_computation(tmp_path):
    """Step t is supervised by sub-question t+1; rows without a plan or a next sub-question are left out."""
    kg, env, exs, bank = toy_setup()
    write_plans(tmp_path / "subq.jsonl", [plan("q0", ["only one"]), plan("q2", ["step one", "step two"])])
    pp = PPReward.build(tmp_path / "subq.jsonl", exs, kg, FakeEncoder(), 3, guide="plan", keep_subq=True)
    pol = make_policy(env, legat_layers=2).eval()
    toks, mask, topics, _ = toy_batch(kg, bank, exs)
    batch = sample_rollouts(env, pol, toks, mask, topics, 2, 3, 0.0)
    got = lookahead_supervision(env, batch, topics.repeat_interleave(2), pp, pp.rows(exs).repeat_interleave(2))

    R, sq = env.num_relations, pp.subq_vecs[pp.row_of["q2"], 1].float()
    errors = []
    for row in [2 * [e.id for e in exs].index("q2") + i for i in range(2)]:
        cur = int(topics[row // 2])
        for k in range(env.action_rel.shape[1]):
            if env.action_mask[cur, k]:
                nxt = int(env.action_ent[cur, k])
                rels = [int(r) for r in env.action_rel[nxt] if int(r) < R]
                c = sum(float(pp.rel_table[r] @ sq) for r in rels) / len(rels)
                errors.append((batch.lookahead[0][row, k].item() - c) ** 2)
    assert got.item() == pytest.approx(sum(errors) / len(errors), abs=1e-4)


def test_lookahead_supervision_is_none_without_targets(tmp_path):
    kg, env, exs, bank = toy_setup()
    write_plans(tmp_path / "subq.jsonl", [plan("q0", ["only one"])])
    pp = PPReward.build(tmp_path / "subq.jsonl", exs, kg, FakeEncoder(), 3, guide="plan", keep_subq=True)
    toks, mask, topics, _ = toy_batch(kg, bank, exs)
    batch = sample_rollouts(env, make_policy(env, legat_layers=2), toks, mask, topics, 1, 3, 0.0)
    assert lookahead_supervision(env, batch, topics, pp, pp.rows(exs)) is None


def test_lookahead_loss_is_minimised_by_training(tmp_path):
    kg, env, exs, bank = toy_setup()
    write_plans(tmp_path / "subq.jsonl", [plan(e.id, ["first", "second"]) for e in exs])
    pp = PPReward.build(tmp_path / "subq.jsonl", exs, kg, FakeEncoder(), 3, guide="plan", keep_subq=True)
    pol = make_policy(env, legat_layers=2)
    opt, sc = torch.optim.Adam(pol.parameters(), lr=0.003), torch.amp.GradScaler(enabled=False)
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    cfg = dict(CFG, lookahead_loss_weight=1.0)
    seen = [train_step(env, pol, opt, sc, toks, mask, topics, answers, 0.0, cfg, "cpu", pp=pp,
                       plan_rows=pp.rows(exs), lam=0.0)[0]["lookahead_loss"] for _ in range(60)]
    assert sum(seen[-5:]) < 0.5 * sum(seen[:5])


def test_subquestion_cache_write_is_atomic(tmp_path, monkeypatch):
    """Seeds train in parallel and share the cache, so it must never be visible half-written."""
    kg, _, exs, _ = toy_setup()
    write_plans(tmp_path / "subq.jsonl", [plan("q0", ["x"])])
    cache, targets, real = tmp_path / "vecs.pt", [], torch.save
    monkeypatch.setattr(torch, "save", lambda obj, f, *a, **kw: (targets.append(str(f)), real(obj, f, *a, **kw)))
    PPReward.build(tmp_path / "subq.jsonl", exs, kg, FakeEncoder(), 3, cache_path=cache)
    assert cache.exists() and str(cache) not in targets
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("method", ["pprr-full", "rl+legat"])
def test_train_resume_and_evaluate(tmp_path, method):
    toy_dataset(tmp_path)
    cfg = pp_cfg(tmp_path) if method == "pprr-full" else dict(TRAIN_CFG, method=method)
    run_train(tmp_path, cfg, steps=1)
    res = run_train(tmp_path, cfg, resume=True)
    assert res["global_step"] > 1

    ev = _load_script("eval_agent").eval_checkpoint(
        ckpt=tmp_path / "out" / "agent" / "toy" / method / "seed0" / "best.pt", dataset="toy", method=method, seed=0,
        split="dev", encoder=FakeEncoder(L=3, D=QD), data_dir=tmp_path / "data", output_dir=tmp_path / "out", device="cpu")
    assert ev["metrics"]["hits@1"] == res["metrics"]["hits@1"] and ev["metrics"]["f1"] == res["metrics"]["f1"]


def test_legat_config_reaches_the_policy(tmp_path, monkeypatch):
    toy_dataset(tmp_path)
    made, real = [], trainer.PolicyNet
    monkeypatch.setattr(trainer, "PolicyNet", lambda *a, **kw: made.append(real(*a, **kw)) or made[-1])
    run_train(tmp_path, dict(TRAIN_CFG, method="a", legat_layers=1, legat_max_neighbors=5), steps=1)
    run_train(tmp_path, dict(TRAIN_CFG, method="b", use_legat=False), steps=1)   # legat_layers alone does not switch it on
    assert made[0].legat.num_layers == 1 and made[0].legat.max_neighbors == 5
    assert made[1].legat is None


def test_lookahead_weight_without_planner_is_refused(tmp_path):
    toy_dataset(tmp_path)
    with pytest.raises(ValueError, match="use_planner_reward"):
        run_train(tmp_path, dict(TRAIN_CFG, method="x", lookahead_loss_weight=0.1))


def test_centered_targets_subtract_the_average_relation():
    """Centering removes what every relation scores against the sub-question; nodes without real edges stay at 0."""
    _, env, _, _ = toy_setup()
    R = env.num_relations
    rel = torch.nn.functional.normalize(torch.randn(R, 8, generator=torch.Generator().manual_seed(0)) + 3, dim=-1)
    sq = torch.nn.functional.normalize(torch.ones(1, 8), dim=-1)
    nodes = torch.arange(env.num_entities + 1)[None]                     # last one is the PAD entity: no edges
    raw = lookahead_targets(nodes, env.action_rel, env.action_mask, rel, sq)
    got = lookahead_targets(nodes, env.action_rel, env.action_mask, rel, sq, center=True)
    assert torch.allclose(got[0, :-1], raw[0, :-1] - (rel @ sq[0]).mean(), atol=1e-5)
    assert got[0, -1] == 0


def test_center_flag_reaches_the_lookahead_targets(tmp_path, monkeypatch):
    toy_dataset(tmp_path)
    seen, real = [], trainer.lookahead_targets
    monkeypatch.setattr(trainer, "lookahead_targets", lambda *a, **kw: (seen.append(kw.get("center")), real(*a, **kw))[1])
    for flag in (False, True):
        run_train(tmp_path, pp_cfg(tmp_path, lookahead_center=flag), steps=1)
    assert seen[0] is False and seen[-1] is True
