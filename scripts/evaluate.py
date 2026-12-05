"""Evaluate a predictions file (Hits@1, F1, per-hop) and optionally log it to results.csv.

predictions.jsonl, one line per question:
    {"id": str, "ranked": [entity, ...], "predicted": [entity, ...]}   # "predicted" optional (F1 set)

Example:
    python scripts/evaluate.py --dataset pq-mix --predictions outputs/llm_only/pq-mix/predictions.jsonl --method llm-only
"""
import argparse
import json

from kgqa.data.qa import load_qa
from kgqa.metrics import evaluate
from kgqa.results import log_result
from kgqa.utils.paths import DATA_DIR


def load_predictions(path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(l) for l in f if l.strip())}


def main(args) -> None:
    examples = load_qa(DATA_DIR / "processed" / args.dataset / f"{args.split}.jsonl")
    preds = load_predictions(args.predictions)
    if args.only_predicted:  # evaluating a sample: score only the questions that were predicted
        examples = [ex for ex in examples if ex.id in preds]
    metrics = evaluate(preds, examples)
    print(json.dumps(metrics, indent=2))
    if args.method:
        print("logged ->", log_result(args.method, args.dataset, args.split, metrics, notes=args.notes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="processed subset, e.g. pq-mix, metaqa-3hop")
    ap.add_argument("--split", default="test")
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--only-predicted", action="store_true", help="restrict gold to predicted ids (sampled runs)")
    ap.add_argument("--method", default="", help="if set, append the scores to results.csv under this name")
    ap.add_argument("--notes", default="")
    main(ap.parse_args())
