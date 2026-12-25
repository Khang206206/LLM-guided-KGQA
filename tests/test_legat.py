"""CPU unit tests and B=2560, K=256 scalability benchmark for LEGAT."""
import os
import sys
import time

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from kgqa.agent.env import KGEnv
from kgqa.agent.legat import LEGAT, LEGATLayer, lookahead_loss, lookahead_targets
from kgqa.agent.policy import PolicyNet
from kgqa.data.kg import KnowledgeGraph


def _rss_mb() -> float:
    """Current process resident memory (MB) using stdlib only (works on Windows & Linux)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        k32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return pmc.WorkingSetSize / (1024 * 1024)
        return 0.0
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

TRIPLES = [
    ("a", "r1", "b"),
    ("a", "r2", "c"),
    ("b", "r3", "d"),
    ("c", "r3", "d"),
    ("d", "r1", "e"),
]


def _make_env_policy(triples=TRIPLES, add_inverse=True, max_actions=16, dim=32):
    kg = KnowledgeGraph(triples, add_inverse=add_inverse)
    env = KGEnv(kg, max_hops=3, max_actions=max_actions)
    policy = PolicyNet(
        env.num_entities,
        env.num_relations,
        env.pad_ent,
        env.pad_rel,
        env.start_rel,
        entity_dim=dim,
        relation_dim=dim,
        history_dim=dim,
        legat_dim=dim,
    )
    return kg, env, policy


def test_legat_shapes_and_masked_zeros():
    torch.manual_seed(0)
    _, env, policy = _make_env_policy(max_actions=12, dim=32)
    legat = LEGAT(dim=32, layers=2, max_neighbors=8)
    entities = torch.tensor([0, 1, 2, 0, env.pad_ent], dtype=torch.long)

    g, n = legat(entities, env.action_rel, env.action_ent, env.action_mask, policy.entity_emb, policy.relation_emb)
    assert g.shape == (5, 32)
    assert n.shape == (5, env.action_rel.shape[1])
    assert torch.isfinite(g).all()
    assert torch.isfinite(n).all()

    batch_mask = env.action_mask[entities]
    assert torch.all(n[~batch_mask] == 0.0)
    assert n[batch_mask].abs().max() <= 1.0  # tanh range


def test_legat_no_mask_leakage():
    """Perturbing action_rel and action_ent on mask=False positions must not affect outputs or gradients."""
    torch.manual_seed(1)
    _, env, policy = _make_env_policy(max_actions=12, dim=24)
    legat = LEGAT(dim=24, layers=2, max_neighbors=4).eval()
    entities = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    # Create non-contiguous masked entries + extreme bogus values under mask=False
    rel1 = env.action_rel.clone()
    ent1 = env.action_ent.clone()
    mask = env.action_mask.clone()

    rel2 = rel1.clone()
    ent2 = ent1.clone()
    # Put completely different (even invalid/out-of-range) values wherever mask is False
    rel2[~mask] = 999999
    ent2[~mask] = 999999

    g1, n1 = legat(entities, rel1, ent1, mask, policy.entity_emb, policy.relation_emb)
    loss1 = g1.sum() + n1.sum()
    loss1.backward()
    grads1 = [p.grad.clone() for p in legat.parameters()]

    legat.zero_grad()
    policy.zero_grad()

    g2, n2 = legat(entities, rel2, ent2, mask, policy.entity_emb, policy.relation_emb)
    loss2 = g2.sum() + n2.sum()
    loss2.backward()
    grads2 = [p.grad.clone() for p in legat.parameters()]

    assert torch.allclose(g1, g2, atol=1e-6)
    assert torch.allclose(n1, n2, atol=1e-6)
    for gr1, gr2 in zip(grads1, grads2):
        assert torch.allclose(gr1, gr2, atol=1e-6)


def test_legat_gradient_flow():
    """Gradients must flow through both g and n back to LEGAT parameters, entity_emb, and relation_emb."""
    torch.manual_seed(2)
    _, env, policy = _make_env_policy(max_actions=10, dim=24)
    legat = LEGAT(dim=24, layers=2, max_neighbors=8)
    entities = torch.tensor([0, 1, 2], dtype=torch.long)

    g, n = legat(entities, env.action_rel, env.action_ent, env.action_mask, policy.entity_emb, policy.relation_emb)
    mask = env.action_mask[entities]
    target = torch.full_like(n, 0.5)
    loss = g.pow(2).mean() + lookahead_loss(n, target, mask)
    loss.backward()

    for name, p in legat.named_parameters():
        assert p.grad is not None, f"missing grad for LEGAT.{name}"
        assert p.grad.abs().sum().item() > 0, f"zero grad for LEGAT.{name}"
    assert policy.entity_emb.weight.grad is not None and policy.entity_emb.weight.grad.abs().sum().item() > 0
    assert policy.relation_emb.weight.grad is not None and policy.relation_emb.weight.grad.abs().sum().item() > 0
    # Padding rows in embeddings must keep zero gradient
    assert torch.all(policy.entity_emb.weight.grad[env.pad_ent] == 0.0)
    assert torch.all(policy.relation_emb.weight.grad[env.pad_rel] == 0.0)


def test_legat_residual_when_node_has_no_edges():
    """A node with zero valid edges (action_mask all False) must preserve its embedding via exact residual."""
    torch.manual_seed(3)
    E, R, K, dim = 6, 4, 8, 24
    entity_emb = nn.Embedding(E + 1, dim, padding_idx=E)
    relation_emb = nn.Embedding(R + 3, dim, padding_idx=R + 1)
    action_rel = torch.full((E + 1, K), R + 1, dtype=torch.long)
    action_ent = torch.full((E + 1, K), E, dtype=torch.long)
    action_mask = torch.zeros((E + 1, K), dtype=torch.bool)

    # Give node 0 edges, leave node 3 completely isolated (no edges at all, not even NO_OP)
    action_rel[0, :2] = torch.tensor([0, 1])
    action_ent[0, :2] = torch.tensor([1, 2])
    action_mask[0, :2] = True

    legat = LEGAT(dim=dim, layers=2, max_neighbors=4).eval()
    g, n = legat(torch.tensor([0, 3, E]), action_rel, action_ent, action_mask, entity_emb, relation_emb)

    # Isolated node 3 -> g[1] == entity_emb(3), n[1] == 0
    assert torch.allclose(g[1], entity_emb.weight[3], atol=1e-6)
    assert torch.all(n[1] == 0.0)
    # Pad entity E -> g[2] == 0, n[2] == 0
    assert torch.all(g[2] == 0.0)
    assert torch.all(n[2] == 0.0)
    # Connected node 0 -> updated state differs from initial embedding
    assert not torch.allclose(g[0], entity_emb.weight[0], atol=1e-4)


def test_lookahead_targets_and_loss_exactness():
    """Verify Eq. 10 exact cosine mean over real outgoing relations, excluding NO_OP and pad_rel."""
    kg, env, _ = _make_env_policy(add_inverse=False, max_actions=8, dim=16)
    R = env.num_relations
    d = 8
    torch.manual_seed(4)
    rel_vecs = F.normalize(torch.randn(R, d), dim=-1)
    subq = F.normalize(torch.randn(2, d), dim=-1)

    a, b, d_ent, e_ent = (kg.entity2id[x] for x in ("a", "b", "d", "e"))
    # e_ent has no outgoing real edges (only NO_OP); pad_ent has no edges at all
    next_entities = torch.tensor([[a, b, e_ent, env.pad_ent], [d_ent, a, e_ent, env.pad_ent]], dtype=torch.long)
    c = lookahead_targets(next_entities, env.action_rel, env.action_mask, rel_vecs, subq)

    assert c.shape == (2, 4)
    # Check exact values manually
    for row_i in range(2):
        for col_j in range(4):
            ent_id = int(next_entities[row_i, col_j])
            real_rels = [
                int(r)
                for r, m in zip(env.action_rel[ent_id], env.action_mask[ent_id])
                if m and 0 <= int(r) < R
            ]
            if not real_rels:
                expected = 0.0
            else:
                expected = sum(float((rel_vecs[r] * subq[row_i]).sum()) for r in real_rels) / len(real_rels)
            assert c[row_i, col_j].item() == pytest.approx(expected, abs=1e-5)

    # Zero subq vector (no valid plan) must yield all-zero targets
    c_zero = lookahead_targets(next_entities, env.action_rel, env.action_mask, rel_vecs, torch.zeros_like(subq))
    assert torch.all(c_zero == 0.0)

    # lookahead_loss on valid mask vs empty mask
    n_pred = torch.randn(2, 4, requires_grad=True)
    m = torch.tensor([[True, True, False, False], [True, False, False, False]])
    loss = lookahead_loss(n_pred, c, m)
    expected_loss = F.mse_loss(n_pred[m], c[m])
    assert torch.allclose(loss, expected_loss)

    empty_loss = lookahead_loss(n_pred, c, torch.zeros_like(m))
    assert empty_loss.item() == 0.0
    empty_loss.backward()  # must not fail


def test_legat_scale_b2560_k256_cpu():
    """Must handle B=2560 (128 q x 20 rollouts), K=256, dim=200, layers=2, max_neighbors=32."""
    torch.manual_seed(42)
    E, R, K, dim = 4000, 32, 256, 200
    B_q, n_roll = 128, 20
    B = B_q * n_roll  # 2560

    entity_emb = nn.Embedding(E + 1, dim, padding_idx=E)
    relation_emb = nn.Embedding(R + 3, dim, padding_idx=R + 1)

    # Realistic degree distribution: mix of normal nodes (deg 10..40) and hubs (deg 256)
    action_rel = torch.full((E + 1, K), R + 1, dtype=torch.long)
    action_ent = torch.full((E + 1, K), E, dtype=torch.long)
    action_mask = torch.zeros((E + 1, K), dtype=torch.bool)
    degs = torch.randint(10, 40, (E,))
    degs[:200] = K  # 200 full-fanout hubs
    col_idx = torch.arange(K).unsqueeze(0)
    action_mask[:E] = col_idx < degs.unsqueeze(1)
    action_rel[:E] = torch.randint(0, R, (E, K))
    action_ent[:E] = torch.randint(0, E, (E, K))
    # Column 0 is NO_OP self-loop
    action_rel[:E, 0] = R
    action_ent[:E, 0] = torch.arange(E)
    action_rel[~action_mask] = R + 1
    action_ent[~action_mask] = E

    # Simulate B=2560 rollouts (mix of repeated and distinct entities, including hubs)
    entities = torch.cat([torch.randint(0, 200, (B // 2,)), torch.randint(200, E, (B // 2,))])
    legat = LEGAT(dim=dim, layers=2, max_neighbors=32)

    rss_before = _rss_mb()
    t0 = time.perf_counter()
    g, n = legat(entities, action_rel, action_ent, action_mask, entity_emb, relation_emb)
    rel_text = F.normalize(torch.randn(R, 384), dim=-1)
    subq = F.normalize(torch.randn(B, 384), dim=-1)
    c = lookahead_targets(action_ent[entities], action_rel, action_mask, rel_text, subq)
    loss = g.pow(2).mean() + lookahead_loss(n, c, action_mask[entities])
    loss.backward()
    elapsed = time.perf_counter() - t0
    rss_after = _rss_mb()

    assert g.shape == (B, dim)
    assert n.shape == (B, K)
    assert c.shape == (B, K)
    assert torch.isfinite(loss)
    print(
        f"\n[LEGAT B={B}, K={K} CPU] forward+targets+backward: {elapsed:.2f}s | "
        f"RSS={rss_after:.1f} MB (delta={rss_after - rss_before:+.1f} MB)"
    )


def test_legat_single_layer_and_mixed_precision():
    """Verify layers=1 and autocast (mixed precision) run cleanly without dtype errors."""
    torch.manual_seed(7)
    _, env, policy = _make_env_policy(max_actions=12, dim=32)
    legat = LEGAT(dim=32, layers=1, max_neighbors=8)
    entities = torch.tensor([0, 1, 2], dtype=torch.long)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        g, n = legat(entities, env.action_rel, env.action_ent, env.action_mask, policy.entity_emb, policy.relation_emb)
        loss = g.sum() + lookahead_loss(n, torch.zeros_like(n), env.action_mask[entities])
    loss.backward()
    assert g.shape == (3, 32) and n.shape == (3, env.action_rel.shape[1])
    assert torch.isfinite(loss)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="fp16 autocast is only used on CUDA")
def test_layer_stays_finite_under_fp16_when_f_m_exceeds_the_fp16_range():
    """Hub nodes sum up to 256 messages; on MetaQA f_m passed 65504 after ~20 epochs and the policy became NaN."""
    torch.manual_seed(0)
    layer = LEGATLayer(8).cuda()
    with torch.no_grad():
        layer.f_m[0].weight.mul_(1e4)
        layer.f_m[2].weight.mul_(1e2)
    nodes, rels = torch.randn(4, 8, device="cuda"), torch.randn(5, 8, device="cuda")
    rel_ids = torch.randint(0, 5, (4, 64), device="cuda")
    ent_ids = torch.randint(0, 4, (4, 64), device="cuda")
    mask = torch.ones(4, 64, dtype=torch.bool, device="cuda")
    expected, _ = layer(nodes, nodes, rels, rel_ids, ent_ids, mask)
    with torch.autocast("cuda", dtype=torch.float16):
        out, _ = layer(nodes, nodes, rels, rel_ids, ent_ids, mask)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
