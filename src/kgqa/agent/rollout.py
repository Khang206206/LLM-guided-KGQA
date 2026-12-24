"""Rollout sampling (training), REINFORCE loss and beam search (evaluation). Pure functions: no files, no config."""
from dataclasses import dataclass

import torch


@dataclass
class RolloutBatch:
    final_entities: torch.Tensor   # [B]
    log_probs: torch.Tensor        # [B, T]
    entropies: torch.Tensor        # [B, T]
    rel_paths: torch.Tensor        # [B, T]
    ent_paths: torch.Tensor        # [B, T]
    lookahead: list[torch.Tensor] | None = None  # per step: LEGAT edge scores n [B, max_actions]; None without LEGAT


def graph_state(env, policy, entities: torch.Tensor):
    """LEGAT node states g [B, dim] and edge scores n [B, max_actions] of `entities`; (None, None) without LEGAT."""
    legat = getattr(policy, "legat", None)
    if legat is None:
        return None, None
    return legat(entities, env.action_rel, env.action_ent, env.action_mask, policy.entity_emb, policy.relation_emb)


def sample_rollouts(env, policy, q_tokens: torch.Tensor, q_mask: torch.Tensor, topic_entities: torch.Tensor,
                    num_rollouts: int = 20, max_hops: int = 3, action_dropout: float = 0.1) -> RolloutBatch:
    """q_tokens/q_mask/topic_entities are per question [Bq]; each question gets num_rollouts rows (row i -> question i // num_rollouts)."""
    device = topic_entities.device
    q_batch_idx = torch.arange(len(topic_entities), device=device).repeat_interleave(num_rollouts)
    cur = topic_entities.repeat_interleave(num_rollouts)
    state = policy.init_history(len(cur), device)
    logps, ents, rels, ent_path, lookahead = [], [], [], [], []
    for t in range(max_hops):
        rel_ids, ent_ids, mask = env.actions(cur)
        g, n = graph_state(env, policy, cur)
        lookahead.append(n)
        q_proj = policy.project_questions(t, q_tokens)
        log_probs, eff = policy.step(t, state, q_proj, q_mask, q_batch_idx, rel_ids, ent_ids, mask, g_t=g,
                                     action_dropout=action_dropout)
        pick = torch.distributions.Categorical(logits=log_probs).sample()
        rows = torch.arange(len(cur), device=device)
        logps.append(log_probs[rows, pick])
        ents.append(-(log_probs.exp() * log_probs.masked_fill(~eff, 0.0)).sum(-1))
        rels.append(rel_ids[rows, pick])
        cur = ent_ids[rows, pick]
        ent_path.append(cur)
        state = policy.update_history(rels[-1], state)
    stack = lambda xs: torch.stack(xs, dim=1)  # noqa: E731
    return RolloutBatch(cur, stack(logps), stack(ents), stack(rels), stack(ent_path),
                        None if lookahead[0] is None else lookahead)


def reinforce_loss(batch: RolloutBatch, step_rewards: torch.Tensor, baseline: float, gamma: float = 0.95,
                   entropy_beta: float = 0.02, per_question: int = 0) -> tuple[torch.Tensor, dict[str, float]]:
    """G_t = sum_{k>=t} gamma^(k-t) r_k ; A_t = G_t - baseline ; loss = -(A.detach() * logp).sum(1).mean() - beta * entropy."""
    T = step_rewards.shape[1]
    returns = torch.zeros_like(step_rewards)
    running = torch.zeros(step_rewards.shape[0], device=step_rewards.device)
    for t in reversed(range(T)):
        running = step_rewards[:, t] + gamma * running
        returns[:, t] = running
    if per_question:  # rows are grouped by question: baseline = mean return of that question's rollouts at each step
        grouped = returns.view(-1, per_question, T)
        baseline = grouped.mean(1, keepdim=True).expand_as(grouped).reshape_as(returns)
    advantage = returns - baseline
    pg_loss = -(advantage.detach() * batch.log_probs).sum(1).mean()
    entropy = batch.entropies.sum(1).mean()
    total = pg_loss - entropy_beta * entropy
    return total, {"loss": total.item(), "pg_loss": pg_loss.item(), "entropy": entropy.item()}


@dataclass
class BeamResult:
    ranked_entities: list[int]
    ranked_scores: list[float]
    best_rel_path: list[int]
    best_ent_path: list[int]
    best_score: float
    predicted_entities: set[int]


@torch.no_grad()
def beam_search(env, policy, q_tokens: torch.Tensor, q_mask: torch.Tensor, topic_entities: torch.Tensor,
                beam_size: int = 32, max_hops: int = 3) -> list[BeamResult]:
    """Beam search over max_hops steps. An entity's score is its best path's log-probability; the
    answer SET (for F1) is everything the best beam's relation sequence reaches on the full KG."""
    policy.eval()
    device = topic_entities.device
    Bq, W = len(topic_entities), 1
    cur = topic_entities[:, None]                               # [Bq, W]
    scores = torch.zeros(Bq, 1, device=device)
    state = policy.init_history(Bq, device)
    rel_paths = torch.zeros(Bq, 1, 0, dtype=torch.long, device=device)
    ent_paths = torch.zeros(Bq, 1, 0, dtype=torch.long, device=device)
    for t in range(max_hops):
        rel, ent, mask = env.actions(cur.reshape(-1))
        K = rel.shape[1]
        q_idx = torch.arange(Bq, device=device).repeat_interleave(W)
        g, _ = graph_state(env, policy, cur.reshape(-1))
        lp, _ = policy.step(t, state, policy.project_questions(t, q_tokens), q_mask, q_idx, rel, ent, mask, g_t=g)
        lp = lp.masked_fill(~mask, float("-inf"))
        total = (scores.reshape(-1, 1) + lp).reshape(Bq, W * K)
        n = min(beam_size, W * K)
        scores, idx = total.topk(n, dim=-1)
        src, act = idx // K, idx % K
        rows = (torch.arange(Bq, device=device)[:, None] * W + src).reshape(-1)       # row in the flat [Bq*W] batch
        pick = lambda x: x[rows, act.reshape(-1)].reshape(Bq, n)                        # noqa: E731
        new_rel, new_ent = pick(rel), pick(ent)
        state = policy.update_history(new_rel.reshape(-1), tuple(s[rows] for s in state))
        rel_paths = torch.cat([rel_paths.reshape(Bq * W, -1)[rows].reshape(Bq, n, -1), new_rel[..., None]], -1)
        ent_paths = torch.cat([ent_paths.reshape(Bq * W, -1)[rows].reshape(Bq, n, -1), new_ent[..., None]], -1)
        cur, W = new_ent, n

    results = []
    for b in range(Bq):
        best: dict[int, float] = {}
        for w in range(W):
            s = scores[b, w].item()
            if s == float("-inf"):
                continue
            e = int(cur[b, w])
            best[e] = max(best.get(e, float("-inf")), s)
        ranked = sorted(best.items(), key=lambda kv: -kv[1])
        rp, ep = rel_paths[b, 0].tolist(), ent_paths[b, 0].tolist()
        predicted = env.follow_relation_path(int(topic_entities[b]), rp) or {ranked[0][0]}
        results.append(BeamResult([e for e, _ in ranked], [s for _, s in ranked], rp, ep, scores[b, 0].item(), predicted))
    return results
