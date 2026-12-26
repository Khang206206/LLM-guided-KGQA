"""Pretrain ConvE on processed/<dataset>/kb.tsv -> $KGQA_OUTPUT_DIR/kge/<dataset>/conve.pt.

--all-triples trains on the whole KG instead of the 90% split -> conve-all-triples.pt (embedding init for the agent, which
walks the whole KG anyway). Nothing is held out, so it runs a fixed number of epochs and reports no link-prediction score.
"""
import argparse
import json
import random
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from kgqa.config import load_config
from kgqa.data.kg import KnowledgeGraph, read_triples
from kgqa.kge import ConvE, build_true_tails, evaluate_filtered, split_triples
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR
from kgqa.utils.seed import set_seed


class OneToNDataset(Dataset):
    """Unique (head, relation) queries paired with all true tail IDs in train."""

    def __init__(self, hr_to_tails: dict[tuple[int, int], list[int]], num_entities: int, label_smoothing: float):
        self.pairs = list(hr_to_tails.keys())
        self.tails = [hr_to_tails[p] for p in self.pairs]
        self.num_entities = num_entities
        self.eps = label_smoothing

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> tuple[int, int, torch.Tensor]:
        h, r = self.pairs[idx]
        target = torch.full((self.num_entities,), self.eps / self.num_entities, dtype=torch.float32)
        target[self.tails[idx]] = 1.0 - self.eps + self.eps / self.num_entities
        return h, r, target


def main(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    cfg.update(cfg.pop("datasets", {}).get(args.dataset, {}))
    all_triples = getattr(args, "all_triples", False)
    if all_triples:
        cfg["epochs"] = cfg.get("all_triples_epochs", cfg["epochs"])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.patience is not None:
        cfg["patience"] = args.patience
    set_seed(args.seed)

    kb_path = DATA_DIR / "processed" / args.dataset / "kb.tsv"
    kg = KnowledgeGraph.from_tsv(kb_path, add_inverse=True)
    raw_triples = read_triples(kb_path)
    train_triples, valid_triples, test_triples = split_triples(raw_triples, kg, seed=args.seed)

    if all_triples:
        train_triples, valid_triples, test_triples = train_triples + valid_triples + test_triples, [], []

    hr_to_tails: dict[tuple[int, int], list[int]] = {}
    for h, r, t in train_triples:
        hr_to_tails.setdefault((h, r), []).append(t)

    all_true_tails = build_true_tails(train_triples + valid_triples + test_triples)
    dataset = OneToNDataset(hr_to_tails, len(kg.entity2id), cfg["label_smoothing"])
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.get("fp16", True) and device.type == "cuda")

    model = ConvE(
        num_entities=len(kg.entity2id),
        num_relations=len(kg.relation2id),
        entity_dim=cfg["entity_dim"],
        relation_dim=cfg["relation_dim"],
        emb_dropout=cfg["emb_dropout"],
        hidden_dropout=cfg["hidden_dropout"],
        feat_dropout=cfg["feat_dropout"],
        num_out_channels=cfg["num_out_channels"],
        kernel_size=cfg["kernel_size"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    out_dir = OUTPUT_DIR / "kge" / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "-all-triples" if all_triples else ""
    ckpt_path, metrics_path = out_dir / f"conve{suffix}.pt", out_dir / f"metrics{suffix}.json"

    best_mrr = -1.0
    best_valid: dict[str, float] = {}
    stale_evals = 0
    start_epoch = 1
    if metrics_path.exists():
        print(f"skip {args.dataset}: already finished ({metrics_path}; delete it to train more)")
        return
    if ckpt_path.exists() and not all_triples:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if ckpt["entity2id"] != kg.entity2id or ckpt["relation2id"] != kg.relation2id:
            raise ValueError(f"{ckpt_path} was trained on a different KG")
        # shortcut: restarts from the best checkpoint with a fresh Adam state; save the optimizer if that hurts MRR.
        model.load_state_dict(ckpt["state_dict"])
        best_valid = ckpt["valid_metrics"]
        best_mrr = best_valid["mrr"]
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"resumed from {ckpt_path} at epoch {start_epoch} (best valid MRR={best_mrr:.4f})")

    print(f"Training ConvE on {args.dataset} ({kg}) | train={len(train_triples)} valid={len(valid_triples)} test={len(test_triples)} | device={device}")
    t0 = time.perf_counter()

    for epoch in range(start_epoch, cfg["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for h, r, y in loader:
            h, r, y = h.to(device), r.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(h, r)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * h.size(0)

        if epoch % args.eval_every == 0 or epoch == cfg["epochs"]:
            avg_loss = total_loss / max(len(dataset), 1)
            if all_triples:
                print(f"Epoch {epoch:3d}/{cfg['epochs']} | loss={avg_loss:.4f}")
                continue
            valid_metrics = evaluate_filtered(model, valid_triples, all_true_tails, device)
            print(
                f"Epoch {epoch:3d}/{cfg['epochs']} | loss={avg_loss:.4f} | "
                f"valid MRR={valid_metrics['mrr']:.4f} H@1={valid_metrics['hits@1']:.4f} H@10={valid_metrics['hits@10']:.4f}"
            )
            if valid_metrics["mrr"] > best_mrr:
                best_mrr = valid_metrics["mrr"]
                best_valid = valid_metrics
                stale_evals = 0
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "config": cfg,
                        "entity2id": kg.entity2id,
                        "relation2id": kg.relation2id,
                        "valid_metrics": best_valid,
                        "epoch": epoch,
                    },
                    ckpt_path,
                )
            else:
                stale_evals += 1
                if stale_evals >= cfg["patience"]:
                    print(f"Early stopping at epoch {epoch} (best valid MRR={best_mrr:.4f})")
                    break

    if all_triples:
        fit = evaluate_filtered(model, train_triples, all_true_tails, device)
        torch.save({"state_dict": model.state_dict(), "config": cfg, "entity2id": kg.entity2id, "relation2id": kg.relation2id,
                    "epoch": cfg["epochs"], "all_triples": True}, ckpt_path)
        summary = {"dataset": args.dataset, "elapsed_s": round(time.perf_counter() - t0, 1), "epochs": cfg["epochs"], "train_fit": fit}
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Train fit [{args.dataset}] MRR={fit['mrr']:.4f} (seen triples, not link prediction) | saved -> {ckpt_path}")
        return

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_metrics = evaluate_filtered(model, test_triples, all_true_tails, device)
    ckpt["metrics"] = test_metrics
    torch.save(ckpt, ckpt_path)

    elapsed = time.perf_counter() - t0
    summary = {"dataset": args.dataset, "elapsed_s": round(elapsed, 1), "valid": best_valid, "test": test_metrics}
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Test [{args.dataset}] MRR={test_metrics['mrr']:.4f} | "
        f"H@1={test_metrics['hits@1']:.4f} | H@3={test_metrics['hits@3']:.4f} | H@10={test_metrics['hits@10']:.4f} | saved -> {ckpt_path}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kge/conve.yaml")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--all-triples", action="store_true", help="train on the whole KG for a fixed number of epochs -> conve-all-triples.pt")
    main(ap.parse_args())
