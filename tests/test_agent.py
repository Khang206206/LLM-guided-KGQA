import pytest
import torch

from kgqa.agent.env import KGEnv
from kgqa.data.kg import KnowledgeGraph
from kgqa.data.qa import QAExample

TRIPLES = [("a", "r1", "b"), ("a", "r2", "c"), ("b", "r3", "d"), ("c", "r3", "d")]


@pytest.fixture
def toy_kg():
    return KnowledgeGraph(TRIPLES, add_inverse=True)


def ex(i, q, topic, answers, hops=1):
    return QAExample(id=i, question=q, topic_entity=topic, answers=answers, hops=hops)


# ---------- Task 1: environment ----------

def test_env_special_ids(toy_kg):
    env = KGEnv(toy_kg)
    E, R = len(toy_kg.entity2id), len(toy_kg.relation2id)
    assert (env.num_entities, env.num_relations) == (E, R)
    assert (env.no_op_rel, env.pad_rel, env.start_rel, env.pad_ent) == (R, R + 1, R + 2, E)


def test_env_actions_noop_first(toy_kg):
    env = KGEnv(toy_kg)
    a = toy_kg.entity2id["a"]
    rel, ent, mask = env.actions(torch.tensor([a]))
    assert (rel[0, 0].item(), ent[0, 0].item()) == (env.no_op_rel, a)
    got = {(r.item(), e.item()) for r, e, m in zip(rel[0, 1:], ent[0, 1:], mask[0, 1:]) if m}
    assert got == set(toy_kg.neighbors(a))
    assert mask[0].sum().item() == 1 + len(toy_kg.neighbors(a))


def test_env_isolated_entity_only_noop():
    kg = KnowledgeGraph(TRIPLES, add_inverse=False)
    env = KGEnv(kg)
    d = kg.entity2id["d"]
    rel, ent, mask = env.actions(torch.tensor([d]))
    assert mask.sum().item() == 1 and rel.shape[1] == 1


def hub_kg(n=600):
    return KnowledgeGraph([("hub", f"r{i % 7}", f"t{i}") for i in range(n)], add_inverse=True)


def test_env_truncation_deterministic():
    kg = hub_kg()
    h = kg.entity2id["hub"]
    e1, e2, e3 = KGEnv(kg, seed=42), KGEnv(kg, seed=42), KGEnv(kg, seed=7)
    r1, t1, m1 = e1.actions(torch.tensor([h]))
    r2, t2, _ = e2.actions(torch.tensor([h]))
    _, t3, _ = e3.actions(torch.tensor([h]))
    assert m1.sum().item() == 256 and t1[0, 0].item() == h and r1[0, 0].item() == e1.no_op_rel
    assert torch.equal(t1, t2) and torch.equal(r1, r2)
    assert not torch.equal(t1, t3)


def test_count_unreachable(toy_kg):
    examples = [ex("1", "q", "a", ["d"], 2), ex("2", "q", "a", ["zzz"], 1)]  # zzz not in KG
    assert KGEnv(toy_kg).count_unreachable(examples) == (1, 2)
    kg = hub_kg()
    # with a tiny action cap most hub neighbours are cut -> some answers unreachable
    ex_h = [ex(f"h{i}", "q", "hub", [f"t{i}"]) for i in range(50)]
    n_cut, total = KGEnv(kg, max_actions=3).count_unreachable(ex_h)
    assert total == 50 and n_cut > 0
    assert KGEnv(kg, max_actions=1000).count_unreachable(ex_h) == (0, 50)


def test_follow_relation_path(toy_kg):
    env = KGEnv(toy_kg)
    r = toy_kg.relation2id
    a, b, d = (toy_kg.entity2id[x] for x in "abd")
    assert env.follow_relation_path(a, [r["r1"], r["r3"]]) == {d}
    assert env.follow_relation_path(a, [env.no_op_rel, r["r1"], env.no_op_rel]) == {b}
    assert env.follow_relation_path(a, [r["r3"]]) == set()


def test_follow_relation_path_uses_full_kg():
    kg = hub_kg()
    env = KGEnv(kg, max_actions=4)  # table keeps only 3 hub edges, full KG has 600
    h = kg.entity2id["hub"]
    got = env.follow_relation_path(h, [kg.relation2id["r0"]])
    assert len(got) == len([i for i in range(600) if i % 7 == 0])


# ---------- Task 2: token encoder + QuestionBank ----------

from kgqa.encoders.text_encoder import QuestionBank  # noqa: E402


class FakeTokenEncoder:
    def __init__(self, L=5, D=8):
        self.L, self.D, self.calls = L, D, []

    def encode_tokens(self, texts, **kw):
        self.calls.append(list(texts))
        toks = torch.stack([torch.randn(self.L, self.D, generator=torch.Generator().manual_seed(hash(t) % 10_000))
                            for t in texts])
        return toks, torch.ones(len(texts), self.L, dtype=torch.bool)


def test_bank_dedupes_by_template():
    exs = [ex("1", "who directed Alpha?", "Alpha", ["x"]), ex("2", "who directed Beta?", "Beta", ["y"]),
           ex("3", "who wrote Alpha?", "Alpha", ["z"])]
    enc = FakeTokenEncoder()
    bank = QuestionBank.build(exs, enc)
    assert len(bank.template2idx) == 2 and len(enc.calls) == 1 and len(enc.calls[0]) == 2
    idx = bank.index_examples(exs)
    assert idx[0] == idx[1] != idx[2]


def test_bank_topic_missing_from_question():
    exs = [ex("1", "who directed it?", "Alpha", ["x"]), ex("2", "who directed Beta?", "Beta", ["y"])]
    bank = QuestionBank.build(exs, FakeTokenEncoder())
    assert bank.topic_missing == 0.5
    assert len(bank.template2idx) == 2 and "who directed it?" in bank.template2idx


def test_bank_gather_shapes_dtype():
    exs = [ex("1", "q Alpha", "Alpha", ["x"]), ex("2", "r Alpha", "Alpha", ["x"])]
    bank = QuestionBank.build(exs, FakeTokenEncoder(L=5, D=8))
    toks, mask = bank.gather(torch.tensor([0, 1, 0]))
    assert toks.shape == (3, 5, 8) and toks.dtype == torch.float32 and mask.dtype == torch.bool
    assert torch.allclose(toks[0], toks[2])
    assert bank.tokens.dtype == torch.float16
    with pytest.raises(KeyError):
        bank.index_examples([ex("9", "unseen Alpha", "Alpha", ["x"])])


def test_encode_tokens_real_model():
    st = pytest.importorskip("sentence_transformers")
    from kgqa.encoders.text_encoder import TextEncoder
    try:
        enc = TextEncoder("intfloat/multilingual-e5-small", query_prefix="query: ")
    except Exception:
        pytest.skip("model not available offline")
    toks, mask = enc.encode_tokens(["who directed <E>?", "hi"])
    assert toks.shape[-1] == 384 and toks.shape[:2] == mask.shape and mask.any(1).all()


# ---------- Task 3: policy ----------

import math  # noqa: E402

from kgqa.agent.policy import PolicyNet  # noqa: E402

QD = 8


def make_policy(env, **kw):
    torch.manual_seed(0)
    return PolicyNet(env.num_entities, env.num_relations, env.pad_ent, env.pad_rel, env.start_rel, q_dim=QD, **kw)


def policy_inputs(env, kg, names, nq=2, L=4):
    ents = torch.tensor([kg.entity2id[n] for n in names])
    rel, ent, mask = env.actions(ents)
    q_tokens = torch.randn(nq, L, QD, generator=torch.Generator().manual_seed(1))
    q_mask = torch.ones(nq, L, dtype=torch.bool)
    q_mask[1, -1] = False
    q_idx = torch.arange(len(names)) % nq
    return rel, ent, mask, q_tokens, q_mask, q_idx


def test_policy_probs_normalized_and_masked(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).eval()
    rel, ent, mask, qt, qm, qi = policy_inputs(env, toy_kg, ["a", "b", "d"])
    lp, eff = pol.step(0, pol.init_history(3, "cpu"), pol.project_questions(0, qt), qm, qi, rel, ent, mask)
    assert lp.dtype == torch.float32
    assert torch.allclose(lp.exp().sum(-1), torch.ones(3), atol=1e-5)
    assert (lp.exp()[~mask] < 1e-6).all() and torch.equal(eff, mask)


def test_policy_isolated_entity_no_nan():
    kg = KnowledgeGraph(TRIPLES, add_inverse=False)
    env = KGEnv(kg)
    pol = make_policy(env).train()
    rel, ent, mask, qt, qm, qi = policy_inputs(env, kg, ["d", "d"])
    assert rel.shape[1] == 1
    lp, eff = pol.step(0, pol.init_history(2, "cpu"), pol.project_questions(0, qt), qm, qi, rel, ent, mask,
                       action_dropout=0.9)
    assert not torch.isnan(lp).any() and eff[:, 0].all() and torch.allclose(lp.exp()[:, 0], torch.ones(2))


def test_policy_dropout_never_drops_noop(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).train()
    rel, ent, mask, qt, qm, qi = policy_inputs(env, toy_kg, ["a", "b"])
    qp, st = pol.project_questions(0, qt), pol.init_history(2, "cpu")
    for _ in range(200):
        lp, eff = pol.step(0, st, qp, qm, qi, rel, ent, mask, action_dropout=0.9)
        assert eff[:, 0].all() and not torch.isnan(lp).any()


def test_policy_attention_dedup_matches_naive(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).eval()
    names = ["a", "b", "a", "c", "d", "a"]  # repeated (question, entity) -> repeated (question, relation) pairs
    rel, ent, mask, qt, qm, qi = policy_inputs(env, toy_kg, names)
    st = pol.init_history(len(names), "cpu")
    qp = pol.project_questions(0, qt)
    got, _ = pol.step(0, st, qp, qm, qi, rel, ent, mask)
    h = st[0]
    logits = torch.full(mask.shape, -1e9)
    for b in range(len(names)):
        for k in range(mask.shape[1]):
            if not mask[b, k]:
                continue
            q, r = qp[qi[b]], pol.relation_emb(rel[b, k])
            sc = (q @ r / math.sqrt(q.shape[-1])).masked_fill(~qm[qi[b]], float("-inf")).softmax(0)
            ctx = sc @ q
            x = pol.W_dh(h[b]) + pol.W_dq(ctx) + pol.W_dg(torch.zeros(pol.W_dg.in_features))
            act = torch.cat([pol.relation_emb(rel[b, k]), pol.entity_emb(ent[b, k])])
            logits[b, k] = pol.W_c(torch.relu(x)) @ act
    assert torch.allclose(got, logits.log_softmax(-1), atol=1e-5)


def test_policy_history_changes_scores(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).eval()
    rel, ent, mask, qt, qm, qi = policy_inputs(env, toy_kg, ["a", "a"])
    qp = pol.project_questions(0, qt)
    s1 = pol.update_history(torch.tensor([0, 1]), pol.init_history(2, "cpu"))
    lp, _ = pol.step(0, s1, qp, qm, qi, rel, ent, mask)
    assert not torch.allclose(lp[0], lp[1])


# ---------- Task 4: rollouts + REINFORCE loss ----------

from kgqa.agent.rollout import RolloutBatch, reinforce_loss, sample_rollouts  # noqa: E402


def test_reinforce_loss_values():
    lp = torch.tensor([[-1.0, -2.0, -3.0]], requires_grad=True)
    batch = RolloutBatch(final_entities=torch.zeros(1, dtype=torch.long), log_probs=lp,
                         entropies=torch.full((1, 3), 0.5), rel_paths=torch.zeros(1, 3, dtype=torch.long),
                         ent_paths=torch.zeros(1, 3, dtype=torch.long))
    rew = torch.tensor([[0.0, 0.0, 1.0]])
    loss, stats = reinforce_loss(batch, rew, baseline=0.5, gamma=0.95, entropy_beta=0.02)
    adv = torch.tensor([0.95**2 - 0.5, 0.95 - 0.5, 1 - 0.5])
    pg = -(adv * torch.tensor([-1.0, -2.0, -3.0])).sum().item()
    assert stats["pg_loss"] == pytest.approx(pg, abs=1e-5)
    assert stats["entropy"] == pytest.approx(1.5) and stats["loss"] == pytest.approx(pg - 0.02 * 1.5, abs=1e-5)
    loss.backward()
    # positive advantage -> descending the loss raises log_prob (grad is negative)
    assert (lp.grad < 0).all()


def test_sample_rollouts_shapes_and_validity(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).train()
    a, b = toy_kg.entity2id["a"], toy_kg.entity2id["b"]
    qt = torch.randn(2, 4, QD)
    qm = torch.ones(2, 4, dtype=torch.bool)
    out = sample_rollouts(env, pol, qt, qm, torch.tensor([a, b]), num_rollouts=4, max_hops=3, action_dropout=0.1)
    assert out.final_entities.shape == (8,) and out.log_probs.shape == (8, 3) and out.entropies.shape == (8, 3)
    assert torch.equal(out.final_entities, out.ent_paths[:, -1])
    prev = torch.tensor([a] * 4 + [b] * 4)
    for t in range(3):
        for i in range(8):
            rels, ents, m = env.actions(prev[i : i + 1])
            valid = {(r.item(), e.item()) for r, e, mm in zip(rels[0], ents[0], m[0]) if mm}
            assert (out.rel_paths[i, t].item(), out.ent_paths[i, t].item()) in valid
        prev = out.ent_paths[:, t]
    assert (out.log_probs <= 0).all() and (out.entropies >= 0).all()


def test_sample_rollouts_noop_keeps_entity(toy_kg):
    env = KGEnv(toy_kg)
    pol = make_policy(env).train()
    d = toy_kg.entity2id["d"]
    out = sample_rollouts(env, pol, torch.randn(1, 4, QD), torch.ones(1, 4, dtype=torch.bool),
                          torch.tensor([d]), num_rollouts=16)
    stayed = out.rel_paths == env.no_op_rel
    assert stayed.any()
    prev = torch.cat([torch.full((16, 1), d), out.ent_paths[:, :-1]], 1)
    assert torch.equal(out.ent_paths[stayed], prev[stayed])


# ---------- Task 5: beam search ----------

from kgqa.agent.rollout import beam_search  # noqa: E402


class ScriptedPolicy:
    """Log-prob of an action = table[(step, rel, ent)] (default -5); no learning, no history."""

    def __init__(self, table):
        self.table = table

    def eval(self):
        return self

    def init_history(self, n, device):
        return (torch.zeros(n, 1), torch.zeros(n, 1))

    def update_history(self, rel_ids, state):
        return (torch.zeros(len(rel_ids), 1), torch.zeros(len(rel_ids), 1))

    def project_questions(self, step, q_tokens):
        return q_tokens

    def step(self, step, state, q_proj, q_mask, q_idx, rel, ent, mask, g_t=None, action_dropout=0.0):
        lp = torch.full(rel.shape, -1e9)
        for b in range(rel.shape[0]):
            for k in range(rel.shape[1]):
                if mask[b, k]:
                    lp[b, k] = self.table.get((step, rel[b, k].item(), ent[b, k].item()), -5.0)
        return lp, mask


def run_beam(kg, table, topic, beam=32):
    env = KGEnv(kg)
    pol = ScriptedPolicy(table)
    res = beam_search(env, pol, torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool),
                      torch.tensor([kg.entity2id[topic]]), beam_size=beam)[0]
    return env, res


def test_beam_finds_best_path(toy_kg):
    r, e = toy_kg.relation2id, toy_kg.entity2id
    env = KGEnv(toy_kg)
    table = {(0, r["r1"], e["b"]): -0.1, (1, r["r3"], e["d"]): -0.2, (2, env.no_op_rel, e["d"]): -0.1}
    env, res = run_beam(toy_kg, table, "a")
    assert res.ranked_entities[0] == e["d"]
    assert res.best_rel_path == [r["r1"], r["r3"], env.no_op_rel]
    assert res.best_ent_path == [e["b"], e["d"], e["d"]]
    assert res.best_score == pytest.approx(-0.4, abs=1e-5)


def test_beam_predicted_follows_full_kg(toy_kg):
    r, e = toy_kg.relation2id, toy_kg.entity2id
    env = KGEnv(toy_kg)
    table = {(0, env.no_op_rel, e["d"]): -0.1, (1, r["r3_inv"], e["b"]): -0.1, (2, env.no_op_rel, e["b"]): -0.1}
    _, res = run_beam(toy_kg, table, "d")
    assert res.ranked_entities[0] == e["b"]
    assert res.predicted_entities == {e["b"], e["c"]}


def test_beam_scores_sorted_and_unique(toy_kg):
    _, res = run_beam(toy_kg, {}, "a")
    assert len(set(res.ranked_entities)) == len(res.ranked_entities)
    assert res.ranked_scores == sorted(res.ranked_scores, reverse=True)
    assert all(s > -1e8 for s in res.ranked_scores)


def test_beam_width_one_is_greedy(toy_kg):
    r, e = toy_kg.relation2id, toy_kg.entity2id
    table = {(0, r["r2"], e["c"]): -0.1, (1, r["r3"], e["d"]): -0.1}
    env, res = run_beam(toy_kg, table, "a", beam=1)
    assert res.best_rel_path[:2] == [r["r2"], r["r3"]] and len(res.ranked_entities) == 1


# ---------- Task 6: train_step, reference baselines, evaluation ----------

from kgqa.agent.reward import terminal_reward  # noqa: E402
from kgqa.agent.trainer import evaluate_baselines, evaluate_policy, train_step  # noqa: E402
from kgqa.encoders.text_encoder import QuestionBank  # noqa: E402,F811

CFG = dict(num_rollouts=20, max_hops=3, action_dropout=0.0, gamma=0.95, entropy_beta=0.02, baseline_decay=0.05,
           grad_clip=5.0, fp16=False, beam_size=32, eval_batch_size=8, lr=0.003)

TOY = [("s", "r1", "a"), ("s", "r2", "b"), ("a", "r3", "c"), ("b", "r3", "d"), ("c", "r4", "e")]
TOY_Q = [("q0", ["a"], 1), ("q1", ["b"], 1), ("q2", ["c"], 2), ("q3", ["d"], 2), ("q4", ["e"], 3)]


def toy_setup():
    kg = KnowledgeGraph(TOY, add_inverse=True)
    env = KGEnv(kg)
    exs = [ex(f"{q}", f"{q} s", "s", ans, h) for q, ans, h in TOY_Q]
    gen = torch.Generator().manual_seed(3)
    bank = QuestionBank(torch.randn(len(exs), 3, QD, generator=gen).half(), torch.ones(len(exs), 3, dtype=torch.bool),
                        {f"{q} <E>": i for i, (q, _, _) in enumerate(TOY_Q)})
    return kg, env, exs, bank


def toy_batch(kg, bank, exs):
    qi = torch.tensor(bank.index_examples(exs))
    toks, mask = bank.gather(qi)
    topics = torch.tensor([kg.entity2id[e.topic_entity] for e in exs])
    answers = [{kg.entity2id[a] for a in e.answers} for e in exs]
    return toks, mask, topics, answers


def test_stay_baseline_gets_credit_when_topic_is_answer(toy_kg):
    env = KGEnv(toy_kg)
    exs = [ex("1", "q a", "a", ["a", "b"]), ex("2", "q a", "a", ["d"])]
    out = evaluate_baselines(env, exs)
    assert out["stay"]["hits@1"] == 0.5
    assert out["unreachable_dev"]["total"] == 2


def test_terminal_reward_topic_in_answers():
    assert terminal_reward(3, {3, 9}) == 1.0 and terminal_reward(4, {3, 9}) == 0.0


def test_random_walk_deterministic_with_seed(toy_kg):
    env = KGEnv(toy_kg)
    exs = [ex(str(i), "q a", "a", ["d"]) for i in range(20)]
    assert evaluate_baselines(env, exs, seed=1)["random_walk"] == evaluate_baselines(env, exs, seed=1)["random_walk"]


def test_evaluate_policy_unknown_topic():
    kg, env, exs, bank = toy_setup()
    pol = make_policy(env)
    ghost = ex("ghost", "q0 ghost", "ghost", ["a"], 1)
    bank.template2idx["q0 <E>"] = 0
    metrics, records = evaluate_policy(env, pol, bank, exs + [ghost], CFG, "cpu")
    by_id = {r["id"]: r for r in records}
    assert by_id["ghost"]["ranked"] == [] and metrics["n"] == len(exs) + 1
    assert all(len(r["best_path"]) == 3 for r in records if r["id"] != "ghost")


def test_train_step_updates_params_and_baseline():
    kg, env, exs, bank = toy_setup()
    pol = make_policy(env)
    opt = torch.optim.Adam(pol.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler(enabled=False)
    before = [p.detach().clone() for p in pol.parameters()]
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    stats, base = train_step(env, pol, opt, scaler, toks, mask, topics, answers, 0.0, CFG, "cpu")
    assert any(not torch.equal(a, b) for a, b in zip(before, pol.parameters()))
    assert base == pytest.approx(0.05 * stats["reward"]) and not math.isnan(stats["loss"])
    assert stats["grad_norm"] >= 0


def test_toy_reinforce_learns():
    kg, env, exs, bank = toy_setup()
    pol = make_policy(env)
    opt = torch.optim.Adam(pol.parameters(), lr=CFG["lr"])
    scaler = torch.amp.GradScaler(enabled=False)
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    base = 0.0
    # Strong entropy bonus: at CFG's 0.02 about half of all RNG seeds get stuck below 100% (0.3 passed 20/20).
    cfg = dict(CFG, entropy_beta=0.3)
    for _ in range(300):
        _, base = train_step(env, pol, opt, scaler, toks, mask, topics, answers, base, cfg, "cpu")
    metrics, _ = evaluate_policy(env, pol, bank, exs, cfg, "cpu")
    assert metrics["hits@1"] == 1.0


# ---------- Task 7: checkpoint, training loop, config ----------

import json  # noqa: E402

from kgqa.agent.trainer import load_checkpoint, save_checkpoint, train  # noqa: E402
from kgqa.config import load_config  # noqa: E402


def fresh_policy(env):
    pol = make_policy(env)
    return pol, torch.optim.Adam(pol.parameters(), lr=0.01), torch.amp.GradScaler(enabled=False)


def test_checkpoint_roundtrip(tmp_path):
    kg, env, exs, bank = toy_setup()
    pol, opt, sc = fresh_policy(env)
    toks, mask, topics, answers = toy_batch(kg, bank, exs)
    base = 0.0
    for _ in range(5):
        _, base = train_step(env, pol, opt, sc, toks, mask, topics, answers, base, CFG, "cpu")
    save_checkpoint(tmp_path / "c.pt", policy=pol, optimizer=opt, scaler=sc, baseline=base, global_step=5, epoch=1,
                    best_dev_hits1=0.4, kg=kg, cfg=CFG)
    pol2, opt2, sc2 = fresh_policy(env)
    st = load_checkpoint(tmp_path / "c.pt", policy=pol2, optimizer=opt2, scaler=sc2, kg=kg, device="cpu")
    assert st == {"baseline": base, "global_step": 5, "epoch": 1, "best_dev_hits1": 0.4}
    assert all(torch.equal(a, b) for a, b in zip(pol.state_dict().values(), pol2.state_dict().values()))
    r1 = beam_search(env, pol.eval(), toks, mask, topics, 8, 3)
    r2 = beam_search(env, pol2.eval(), toks, mask, topics, 8, 3)
    assert [r.ranked_entities for r in r1] == [r.ranked_entities for r in r2]


def test_checkpoint_rejects_different_kg(tmp_path):
    kg, env, exs, bank = toy_setup()
    pol, opt, sc = fresh_policy(env)
    save_checkpoint(tmp_path / "c.pt", policy=pol, optimizer=opt, scaler=sc, baseline=0.0, global_step=0, epoch=0,
                    best_dev_hits1=-1.0, kg=kg, cfg=CFG)
    other = KnowledgeGraph([("x", "r9", "y")])
    with pytest.raises(ValueError):
        load_checkpoint(tmp_path / "c.pt", policy=pol, optimizer=opt, scaler=sc, kg=other, device="cpu")


def test_rl_only_config():
    cfg = load_config("configs/agent/rl_only.yaml", dataset="pq-mix")
    assert cfg["method"] == "rl-only" and cfg["use_legat"] is False and cfg["use_planner_reward"] is False
    assert (cfg["max_actions"], cfg["batch_size"], cfg["num_rollouts"], cfg["beam_size"]) == (256, 128, 20, 32)


def test_train_resume_with_steps_already_done(tmp_path):
    from kgqa.data.qa import save_qa
    ds = tmp_path / "data" / "processed" / "toy"
    ds.mkdir(parents=True)
    (ds / "kb.tsv").write_text("".join(f"{h}\t{r}\t{t}\n" for h, r, t in TOY), encoding="utf-8")
    exs = [ex(q, f"{q} s", "s", ans, h) for q, ans, h in TOY_Q]
    save_qa(exs, ds / "train.jsonl")
    save_qa(exs, ds / "dev.jsonl")
    cfg = dict(CFG, method="rl-only", max_actions=256, history_dim=16, hidden_dim=16, batch_size=4, epochs=2,
               eval_every=1, log_every=1, lr=0.01)
    kw = dict(encoder=FakeTokenEncoder(L=3, D=QD), data_dir=tmp_path / "data", output_dir=tmp_path / "out")
    r1 = train(cfg, "toy", seed=0, steps=3, **kw)
    assert r1["global_step"] == 3
    r2 = train(cfg, "toy", seed=0, steps=3, resume=True, **kw)
    assert r2["global_step"] == 3
    run = tmp_path / "out" / "agent" / "toy" / "rl-only" / "seed0"
    assert (run / "last.pt").exists() and (run / "best.pt").exists()
    rows = [json.loads(l) for l in (run / "predictions_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len(exs) and set(rows[0]) == {"id", "ranked", "predicted", "best_path", "best_score"}
    csv_text = (tmp_path / "out" / "results.csv").read_text(encoding="utf-8")
    assert "rl-only" in csv_text and "seed=0 kge=0 train=toy steps=3" in csv_text


def test_reinforce_loss_per_question_baseline():
    # two questions x two rollouts: the baseline of each rollout is its own question's mean return, so advantages sum to 0 per question
    lp = torch.zeros(4, 3, requires_grad=True)
    batch = RolloutBatch(final_entities=torch.zeros(4, dtype=torch.long), log_probs=lp, entropies=torch.zeros(4, 3),
                         rel_paths=torch.zeros(4, 3, dtype=torch.long), ent_paths=torch.zeros(4, 3, dtype=torch.long))
    rew = torch.zeros(4, 3)
    rew[:, -1] = torch.tensor([1.0, 0.0, 1.0, 1.0])  # question 0 mixed, question 1 all correct
    loss, _ = reinforce_loss(batch, rew, baseline=123.0, gamma=1.0, entropy_beta=0.0, per_question=2)
    loss.backward()
    g = -lp.grad * 4  # d(loss)/d(logp) = -A / B, so A = -grad * B
    assert torch.allclose(g[:, 0], torch.tensor([0.5, -0.5, 0.0, 0.0]))  # all-correct question: no gradient signal
