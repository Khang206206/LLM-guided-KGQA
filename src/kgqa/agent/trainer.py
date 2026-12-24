"""Training / evaluation logic for the RL agent (scripts/train_agent.py is a thin CLI over this)."""
import contextlib

import numpy as np
import torch

from ..metrics import evaluate
from .legat import lookahead_loss, lookahead_targets
from .reward import terminal_reward
from .rollout import beam_search, reinforce_loss, sample_rollouts


def lookahead_supervision(env, batch, topics: torch.Tensor, pp, plan_rows: torch.Tensor,
                          center: bool = False) -> torch.Tensor | None:
    """LEGAT lookahead loss (Eq. 10), averaged over steps; topics / plan_rows are per rollout [B].

    The score of an edge e_t -> e' at step t rates the relations leaving e', i.e. the NEXT hop, so its target uses
    sub-question t+1. Rows without a plan or without a next sub-question are left out; None if nothing is left."""
    losses, cur = [], topics
    for t, scores in enumerate(batch.lookahead[:-1]):
        subq = pp.subq_vecs[plan_rows.clamp(min=0), t + 1].float()
        keep = (plan_rows >= 0) & (subq.abs().sum(-1) > 0)
        if keep.any():
            at = cur[keep]
            target = lookahead_targets(env.action_ent[at], env.action_rel, env.action_mask,
                                       pp.rel_table[: pp.num_real], subq[keep], center=center)
            losses.append(lookahead_loss(scores[keep], target, env.action_mask[at]))
        cur = batch.ent_paths[:, t]
    return torch.stack(losses).mean() if losses else None


def train_step(env, policy, optimizer, scaler, q_tokens, q_mask, topic_entities, answers: list[set[int]],
               baseline: float, cfg: dict, device, soft_reward=None, pp=None, plan_rows=None,
               lam: float = 0.0) -> tuple[dict, float]:
    """One REINFORCE update on a batch of questions. Terminal reward: 1 on a gold answer, else f_KGE if `soft_reward` is given, else 0."""
    policy.train()
    n_roll, T = cfg["num_rollouts"], cfg["max_hops"]
    amp = torch.autocast("cuda", dtype=torch.float16) if cfg.get("fp16") and torch.device(device).type == "cuda" \
        else contextlib.nullcontext()
    with amp:
        batch = sample_rollouts(env, policy, q_tokens, q_mask, topic_entities, n_roll, T, cfg["action_dropout"])
        finals = batch.final_entities.tolist()
        rewards = torch.zeros(len(finals), T, device=batch.log_probs.device)
        soft = soft_reward(topic_entities, batch.final_entities, n_roll).tolist() if soft_reward else [None] * len(finals)
        rewards[:, -1] = torch.tensor([terminal_reward(e, answers[i // n_roll], soft[i]) for i, e in enumerate(finals)])
        terminal = rewards[:, -1].mean().item()
        hop = None
        if pp is not None:  # hop rewards from the planner's sub-questions (rows repeat once per rollout)
            hop = pp.hop_rewards(plan_rows.repeat_interleave(n_roll), batch.rel_paths, lam).to(rewards.device)
            rewards = rewards + hop
        loss, stats = reinforce_loss(batch, rewards, baseline, cfg["gamma"], cfg["entropy_beta"],
                                     per_question=n_roll if cfg.get("baseline_mode") == "question" else 0)
        weight = cfg.get("lookahead_loss_weight", 0.0)
        if weight and batch.lookahead is not None and pp is not None:
            look = lookahead_supervision(env, batch, topic_entities.repeat_interleave(n_roll), pp,
                                         plan_rows.repeat_interleave(n_roll), bool(cfg.get("lookahead_center")))
            if look is not None:
                loss = loss + weight * look
                stats.update(loss=loss.item(), lookahead_loss=look.item())
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    stats["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg["grad_clip"]))
    scaler.step(optimizer)
    scaler.update()
    stats["reward"] = terminal  # terminal 0/1 part only, so it stays comparable with rl-only
    target = terminal
    if hop is not None:
        stats["hop_reward"] = hop.sum(1).mean().item()
        # the scalar baseline is subtracted at every step, so with hop rewards it tracks the mean return over steps
        ret, run = torch.zeros_like(rewards), torch.zeros(len(rewards), device=rewards.device)
        for t in reversed(range(T)):
            run = rewards[:, t] + cfg["gamma"] * run
            ret[:, t] = run
        target = ret.mean().item()
    return stats, (1 - cfg["baseline_decay"]) * baseline + cfg["baseline_decay"] * target


def evaluate_baselines(env, examples, seed: int = 42) -> dict:
    """Reference points the trained agent must clearly beat: stay at the topic entity; uniform random walk; unreachable share."""
    kg = env.kg
    stay = {ex.id: {"ranked": [ex.topic_entity], "predicted": [ex.topic_entity]} for ex in examples}
    known = [ex for ex in examples if ex.topic_entity in kg.entity2id]
    gen = torch.Generator().manual_seed(seed)
    cur = torch.tensor([kg.entity2id[ex.topic_entity] for ex in known], dtype=torch.long)
    for _ in range(env.max_hops):
        _, ent, mask = env.actions(cur)
        pick = torch.multinomial(mask.float(), 1, generator=gen)[:, 0]
        cur = ent[torch.arange(len(cur)), pick]
    walk = {ex.id: {"ranked": [kg.id2entity[int(e)]], "predicted": [kg.id2entity[int(e)]]} for ex, e in zip(known, cur)}
    bad, total = env.count_unreachable(examples)
    return {"stay": evaluate(stay, examples), "random_walk": evaluate(walk, examples),
            "unreachable_dev": {"n": bad, "total": total, "pct": bad / max(1, total)}}


def evaluate_policy(env, policy, bank, examples, cfg: dict, device) -> tuple[dict, list[dict]]:
    """Beam search over `examples`; ids -> names; questions with a topic entity outside the KG get an empty prediction."""
    kg = env.kg
    q_all = bank.index_examples(examples)
    names = lambda ids: [kg.id2entity[int(i)] for i in ids]  # noqa: E731
    rel_name = lambda r: "NO_OP" if r == env.no_op_rel else kg.id2relation[r]  # noqa: E731
    records = {ex.id: {"id": ex.id, "ranked": [], "predicted": [], "best_path": [], "best_score": None} for ex in examples}
    known = [i for i, ex in enumerate(examples) if ex.topic_entity in kg.entity2id]
    size = cfg.get("eval_batch_size", 64)
    for s in range(0, len(known), size):
        chunk = known[s : s + size]
        toks, mask = bank.gather(torch.tensor([q_all[i] for i in chunk], device=device))
        topics = torch.tensor([kg.entity2id[examples[i].topic_entity] for i in chunk], device=device)
        for i, res in zip(chunk, beam_search(env, policy, toks, mask, topics, cfg["beam_size"], cfg["max_hops"])):
            records[examples[i].id].update(
                ranked=names(res.ranked_entities), predicted=names(sorted(res.predicted_entities)),
                best_path=[rel_name(r) for r in res.best_rel_path], best_score=res.best_score)
    return evaluate(records, examples), list(records.values())


# ---------------------------------------------------------------- checkpoints and the training loop

import json  # noqa: E402
import random  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from ..data.kg import KnowledgeGraph  # noqa: E402
from ..data.qa import load_qa  # noqa: E402
from ..encoders.text_encoder import QuestionBank, TextEncoder  # noqa: E402
from ..results import log_result  # noqa: E402
from ..utils.paths import DATA_DIR, OUTPUT_DIR  # noqa: E402
from ..utils.seed import set_seed  # noqa: E402
from .env import KGEnv  # noqa: E402
from .kge_link import SoftReward, init_embeddings_from_conve, load_conve  # noqa: E402
from .policy import PolicyNet  # noqa: E402
from .pp import PPReward  # noqa: E402
from .reward import lambda_at  # noqa: E402


def save_checkpoint(path, *, policy, optimizer, scaler, baseline, global_step, epoch, best_dev_hits1, kg, cfg) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "baseline": baseline, "global_step": global_step, "epoch": epoch, "best_dev_hits1": best_dev_hits1,
                "rng_state": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()},
                "entity2id": kg.entity2id, "relation2id": kg.relation2id, "config": cfg}, path)


def load_checkpoint(path, *, policy, optimizer, scaler, kg, device) -> dict:
    ck = torch.load(path, map_location=device, weights_only=False)
    if ck["entity2id"] != kg.entity2id or ck["relation2id"] != kg.relation2id:
        raise ValueError(f"{path} was trained on a different KG (entity/relation ids differ)")
    policy.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scaler.load_state_dict(ck["scaler"])
    random.setstate(ck["rng_state"]["python"])
    np.random.set_state(ck["rng_state"]["numpy"])
    torch.set_rng_state(ck["rng_state"]["torch"].cpu())
    return {k: ck[k] for k in ("baseline", "global_step", "epoch", "best_dev_hits1")}


def _fmt(m: dict) -> str:
    by_hop = " ".join(f"{k}={v['hits@1']:.3f}" for k, v in m.get("by_hop", {}).items())
    return f"Hits@1={m['hits@1']:.4f} F1={m['f1']:.4f} n={m['n']} {by_hop}"


def train(cfg: dict, dataset: str, seed: int, steps: int | None = None, resume: bool = False, encoder=None,
          data_dir=None, output_dir=None) -> dict:
    data_dir, output_dir = Path(data_dir or DATA_DIR), Path(output_dir or OUTPUT_DIR)
    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    supervise = bool(cfg.get("use_legat") and cfg.get("lookahead_loss_weight"))
    if supervise and not cfg.get("use_planner_reward"):
        raise ValueError("lookahead_loss_weight > 0 needs the planner's sub-questions: set use_planner_reward, or the weight to 0")
    ds = data_dir / "processed" / dataset
    kg = KnowledgeGraph.from_tsv(ds / "kb.tsv", add_inverse=True)
    train_all, dev = load_qa(ds / "train.jsonl"), load_qa(ds / "dev.jsonl")
    train_ex = [e for e in train_all if e.topic_entity in kg.entity2id]
    if len(train_ex) < len(train_all):
        print(f"skipped {len(train_all) - len(train_ex)} train questions whose topic entity is not in the KG")

    encoder = encoder or TextEncoder.from_config(cfg, device=device)
    bank = QuestionBank.build(train_all + dev, encoder).to(device)
    env = KGEnv(kg, cfg["max_hops"], cfg["max_actions"])
    base = evaluate_baselines(env, dev, seed)
    print(f"reference points on dev: stay {_fmt(base['stay'])} | random_walk {_fmt(base['random_walk'])} | "
          f"unreachable after edge cap: {base['unreachable_dev']['n']}/{base['unreachable_dev']['total']} "
          f"({base['unreachable_dev']['pct']:.1%})")
    env.to(device)

    policy = PolicyNet(env.num_entities, env.num_relations, env.pad_ent, env.pad_rel, env.start_rel,
                       max_hops=cfg["max_hops"], q_dim=bank.tokens.shape[-1], history_dim=cfg["history_dim"],
                       hidden_dim=cfg["hidden_dim"],
                       legat_layers=cfg.get("legat_layers", 2) if cfg.get("use_legat") else 0,
                       legat_max_neighbors=cfg.get("legat_max_neighbors", 32)).to(device)
    conve = None
    if cfg.get("use_kge_init") or cfg.get("use_soft_reward"):
        conve = load_conve(cfg["kge_ckpt"], kg, device)
        print(f"ConvE loaded from {cfg['kge_ckpt']} (init={bool(cfg.get('use_kge_init'))}, soft_reward={bool(cfg.get('use_soft_reward'))})")
    if cfg.get("use_kge_init"):
        init_embeddings_from_conve(policy, conve, kg)
    soft_reward = SoftReward(conve, device, cfg.get("soft_reward_scale", 1.0)) if cfg.get("use_soft_reward") else None
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler(enabled=bool(cfg.get("fp16")) and device == "cuda")
    out = output_dir / "agent" / dataset / cfg["method"] / f"seed{seed}"
    state = {"baseline": 0.0, "global_step": 0, "epoch": 0, "best_dev_hits1": -1.0}
    if resume and (out / "last.pt").exists():
        state = load_checkpoint(out / "last.pt", policy=policy, optimizer=optimizer, scaler=scaler, kg=kg, device=device)
        print(f"resumed from {out / 'last.pt'} at step {state['global_step']}, epoch {state['epoch']}")

    pp = plan_rows = None
    if cfg.get("use_planner_reward"):
        pp = PPReward.build(cfg["subq_file"], train_ex, kg, encoder, cfg["max_hops"],
                            cache_path=output_dir / "planner" / dataset / "subq_vecs.pt",
                            center=bool(cfg.get("hop_reward_center")),
                            guide=cfg.get("pp_guide", "cosine"), keep_subq=supervise).to(device)
        plan_rows = pp.rows(train_ex)
        print(f"PP reward: valid plan for {int((plan_rows >= 0).sum())}/{len(train_ex)} train questions "
              f"(lambda_init={cfg['lambda_init']}, lambda_decay={cfg['lambda_decay']})")

    q_idx = torch.tensor(bank.index_examples(train_ex))
    topics = torch.tensor([kg.entity2id[e.topic_entity] for e in train_ex])
    answers = [{kg.entity2id[a] for a in e.answers if a in kg.entity2id} for e in train_ex]

    def do_eval(tag: str) -> dict:
        metrics, _ = evaluate_policy(env, policy, bank, dev, cfg, device)
        print(f"[{tag}] dev {_fmt(metrics)}")
        if metrics["hits@1"] > state["best_dev_hits1"]:
            state["best_dev_hits1"] = metrics["hits@1"]
            save_checkpoint(out / "best.pt", policy=policy, optimizer=optimizer, scaler=scaler, kg=kg, cfg=cfg,
                            **{k: state[k] for k in ("baseline", "global_step", "epoch", "best_dev_hits1")})
            print(f"  new best dev Hits@1 {state['best_dev_hits1']:.4f} -> best.pt")
        return metrics

    def save_last() -> None:
        save_checkpoint(out / "last.pt", policy=policy, optimizer=optimizer, scaler=scaler, kg=kg, cfg=cfg,
                        **{k: state[k] for k in ("baseline", "global_step", "epoch", "best_dev_hits1")})

    started, stopped = time.perf_counter(), bool(steps and state["global_step"] >= steps)
    for epoch in range(state["epoch"], cfg["epochs"]):
        if stopped:
            break
        order = torch.randperm(len(train_ex), generator=torch.Generator().manual_seed(seed + epoch))
        n_batches = (len(order) + cfg["batch_size"] - 1) // cfg["batch_size"]
        for b in range(n_batches):
            idx = order[b * cfg["batch_size"] : (b + 1) * cfg["batch_size"]]
            toks, mask = bank.gather(q_idx[idx].to(device))
            stats, state["baseline"] = train_step(env, policy, optimizer, scaler, toks, mask, topics[idx].to(device),
                                                  [answers[i] for i in idx.tolist()], state["baseline"], cfg, device,
                                                  soft_reward, pp,
                                                  None if pp is None else plan_rows[idx].to(device),
                                                  lambda_at(state["global_step"] * cfg["batch_size"],
                                                            float(cfg.get("lambda_init", 1.0)), float(cfg.get("lambda_decay", 0.0))))  # YAML reads 3e-4 as a string
            state["global_step"] += 1
            stopped = bool(steps and state["global_step"] >= steps)
            if state["global_step"] % cfg["log_every"] == 0 or b == n_batches - 1 or stopped:
                print(f"[epoch {epoch + 1}/{cfg['epochs']} | step {state['global_step']}] loss={stats['loss']:.4f} "
                      f"pg={stats['pg_loss']:.4f} "
                      f"{'hop=%.3f ' % stats['hop_reward'] if 'hop_reward' in stats else ''}"
                      f"{'look=%.4f ' % stats['lookahead_loss'] if 'lookahead_loss' in stats else ''}ent={stats['entropy']:.3f} reward={stats['reward']:.3f} "
                      f"baseline={state['baseline']:.3f} ({time.perf_counter() - started:.0f}s)")
            if stopped:
                break
        state["epoch"] = epoch + (0 if stopped else 1)
        if stopped or state["epoch"] % cfg["eval_every"] == 0:
            do_eval(f"epoch {epoch + 1}")
        save_last()
    if (out / "last.pt").exists() is False:
        save_last()

    if (out / "best.pt").exists():
        load_checkpoint(out / "best.pt", policy=policy, optimizer=optimizer, scaler=scaler, kg=kg, device=device)
    metrics, records = evaluate_policy(env, policy, bank, dev, cfg, device)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "predictions_dev.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    log_result(cfg["method"], dataset, "dev", metrics, notes=f"seed={seed} kge={int(bool(cfg.get('use_kge_init') and cfg.get('use_soft_reward')))} train={dataset} "
                     f"steps={state['global_step']} kge_init={int(bool(cfg.get('use_kge_init')))} "
                     f"soft={int(bool(cfg.get('use_soft_reward')))} soft_scale={cfg.get('soft_reward_scale', 1.0)}"
                     + (f" lambda_decay={cfg['lambda_decay']} center={int(bool(cfg.get('hop_reward_center')))} guide={cfg.get('pp_guide', 'cosine')}" if pp is not None else "")
                     + (f" legat_layers={cfg.get('legat_layers', 2)} lookahead={cfg.get('lookahead_loss_weight', 0.0)} look_center={int(bool(cfg.get('lookahead_center')))}" if cfg.get("use_legat") else "")
                     + f" baseline={cfg.get('baseline_mode', 'scalar')}",
               path=output_dir / "results.csv")
    print(f"final dev (best.pt): {_fmt(metrics)}")
    return {"metrics": metrics, "global_step": state["global_step"], "baselines": base}
