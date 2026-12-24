"""Evaluate a trained RL agent checkpoint (`best.pt`) on a test (or dev) dataset.

Loads the checkpoint, checks KG id alignment, encodes questions with the frozen text encoder,
runs `evaluate_policy` (beam search), measures inference latency (`ms_per_q`), writes predictions to
    $KGQA_OUTPUT_DIR/agent/<train_dataset>/<method>/seed<seed>/predictions_<split>_<dataset>.jsonl
and appends metrics to $KGQA_OUTPUT_DIR/results.csv following plan sections 2.3 and 2.4.

Example:
    python scripts/eval_agent.py \
        --ckpt outputs/agent/metaqa-30k/rl-only/seed0/best.pt \
        --dataset metaqa-1hop --method rl-only --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from kgqa.agent.env import KGEnv
from kgqa.agent.policy import PolicyNet
from kgqa.agent.trainer import evaluate_policy
from kgqa.data.kg import KnowledgeGraph
from kgqa.data.qa import load_qa
from kgqa.encoders.text_encoder import QuestionBank, TextEncoder
from kgqa.results import log_result
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR


def _resolve_dataset_dir(dataset: str, data_dir: Path, output_dir: Path) -> Path:
    """Locate processed dataset folder; fall back to outputs/processed_vi/<dataset> for -vi datasets."""
    primary = data_dir / "processed" / dataset
    if (primary / "kb.tsv").exists():
        return primary
    vi_fallback = output_dir / "processed_vi" / dataset
    if (vi_fallback / "kb.tsv").exists():
        return vi_fallback
    return primary


def _infer_train_dataset(ckpt_path: Path, ck_cfg: dict, test_dataset: str) -> str:
    if ck_cfg.get("dataset"):
        return str(ck_cfg["dataset"])
    # Standard layout: outputs/agent/<train_dataset>/<method>/seed<k>/best.pt
    parts = ckpt_path.resolve().parts
    if "agent" in parts:
        idx = parts.index("agent")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return test_dataset


def _build_notes(seed: int, train_dataset: str, ck_cfg: dict, ms_per_q: float, split: str) -> str:
    kge = int(bool(ck_cfg.get("use_kge_init") or ck_cfg.get("use_soft_reward")))
    parts = [f"seed={seed}", f"kge={kge}", f"train={train_dataset}"]
    if split == "test":
        parts.append(f"ms_per_q={ms_per_q:.2f}")
    if ck_cfg.get("use_planner_reward"):
        parts.append(f"lambda_decay={ck_cfg.get('lambda_decay', 0)}")
    return " ".join(parts)


def eval_checkpoint(
    ckpt: str | Path,
    dataset: str,
    method: str,
    seed: int,
    split: str = "test",
    batch_size: int | None = None,
    train_dataset: str | None = None,
    encoder=None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    device: str | None = None,
) -> dict:
    """Evaluate `ckpt` on `dataset`/`split`, write predictions JSONL and log to results.csv."""
    ckpt_path = Path(ckpt)
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    ck_cfg = dict(ck.get("config", {}))
    train_ds = train_dataset or _infer_train_dataset(ckpt_path, ck_cfg, dataset)

    ds_dir = _resolve_dataset_dir(dataset, data_dir, output_dir)
    kg = KnowledgeGraph.from_tsv(ds_dir / "kb.tsv", add_inverse=True)
    if ck["entity2id"] != kg.entity2id or ck["relation2id"] != kg.relation2id:
        raise ValueError(
            f"{ckpt_path} was trained on a different KG than {dataset} "
            f"(entities {len(ck['entity2id'])} vs {len(kg.entity2id)}, "
            f"relations {len(ck['relation2id'])} vs {len(kg.relation2id)})"
        )

    examples = load_qa(ds_dir / f"{split}.jsonl")
    if not examples:
        raise ValueError(f"No QA examples found in {ds_dir / f'{split}.jsonl'}")

    max_hops = int(ck_cfg.get("max_hops", 3))
    max_actions = int(ck_cfg.get("max_actions", 256))
    env = KGEnv(kg, max_hops=max_hops, max_actions=max_actions).to(device)

    state_dict = ck["model"]
    entity_dim = int(state_dict["entity_emb.weight"].shape[1])
    relation_dim = int(state_dict["relation_emb.weight"].shape[1])
    q_dim = int(state_dict["q_projs.0.weight"].shape[1])
    history_dim = int(ck_cfg.get("history_dim", state_dict["W_dh.weight"].shape[1]))
    hidden_dim = int(ck_cfg.get("hidden_dim", state_dict["W_dh.weight"].shape[0]))
    legat_dim = int(state_dict["W_dg.weight"].shape[1])

    policy = PolicyNet(
        env.num_entities,
        env.num_relations,
        env.pad_ent,
        env.pad_rel,
        env.start_rel,
        max_hops=max_hops,
        q_dim=q_dim,
        entity_dim=entity_dim,
        relation_dim=relation_dim,
        history_dim=history_dim,
        hidden_dim=hidden_dim,
        legat_dim=legat_dim,
        legat_layers=int(ck_cfg.get("legat_layers", 2)) if ck_cfg.get("use_legat") else 0,
        legat_max_neighbors=int(ck_cfg.get("legat_max_neighbors", 32)),
    ).to(device)
    policy.load_state_dict(state_dict)
    policy.eval()

    encoder = encoder or TextEncoder.from_config(ck_cfg, device=device)

    eval_cfg = dict(ck_cfg)
    eval_cfg.setdefault("beam_size", 32)
    eval_cfg["max_hops"] = max_hops
    if batch_size is not None:
        eval_cfg["eval_batch_size"] = batch_size

    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    bank = QuestionBank.build(examples, encoder).to(device)
    metrics, records = evaluate_policy(env, policy, bank, examples, eval_cfg, device)
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    ms_per_q = (elapsed_s * 1000.0) / max(1, len(examples))

    pred_dir = output_dir / "agent" / train_ds / method / f"seed{seed}"
    pred_dir.mkdir(parents=True, exist_ok=True)
    pred_path = pred_dir / f"predictions_{split}_{dataset}.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    notes = _build_notes(seed, train_ds, ck_cfg, ms_per_q, split)
    csv_path = log_result(method, dataset, split, metrics, notes=notes, path=output_dir / "results.csv")

    by_hop = " ".join(f"{k}={v['hits@1']:.4f}" for k, v in metrics.get("by_hop", {}).items())
    print(
        f"[{method} | {dataset} ({split}) | seed={seed} | train={train_ds}] "
        f"Hits@1={metrics['hits@1']:.4f} F1={metrics['f1']:.4f} n={metrics['n']} "
        f"{by_hop} | {ms_per_q:.2f} ms/q -> {pred_path}"
    )
    return {
        "metrics": metrics,
        "ms_per_q": ms_per_q,
        "predictions_path": pred_path,
        "results_csv": csv_path,
        "notes": notes,
        "train_dataset": train_ds,
    }


def main(args: argparse.Namespace) -> None:
    eval_checkpoint(
        ckpt=args.ckpt,
        dataset=args.dataset,
        method=args.method,
        seed=args.seed,
        split=args.split,
        batch_size=args.batch_size,
        train_dataset=args.train_dataset,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate a trained RL agent checkpoint on test/dev split.")
    ap.add_argument("--ckpt", required=True, help="Path to best.pt checkpoint")
    ap.add_argument("--dataset", required=True, help="Test dataset name, e.g. pq-mix, metaqa-1hop, metaqa-1hop-vi")
    ap.add_argument("--method", required=True, help="Method name for predictions path & results.csv (e.g. rl-only, rl-only-vi)")
    ap.add_argument("--seed", type=int, required=True, help="Seed index (0, 1, 2)")
    ap.add_argument("--split", default="test", help="Split to evaluate (default: test)")
    ap.add_argument("--batch-size", type=int, default=None, help="Override eval_batch_size for beam search")
    ap.add_argument("--train-dataset", default=None, help="Override train dataset name (default: inferred from ckpt config)")
    main(ap.parse_args())
