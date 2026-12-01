"""Evaluate a predictions file against gold answers (Hits@1).

predictions.jsonl: {"id": str, "ranked": [entity, ...]}
"""
import argparse
import json

from kgqa.data.qa import load_qa
from kgqa.metrics import evaluate


def main(args) -> None:
    gold = {ex.id: ex.answers for ex in load_qa(args.gold)}
    with open(args.predictions, encoding="utf-8") as f:
        preds = {r["id"]: r["ranked"] for r in (json.loads(l) for l in f if l.strip())}
    print(json.dumps(evaluate(preds, gold), indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="processed/<dataset>/test.jsonl")
    ap.add_argument("--predictions", required=True)
    main(ap.parse_args())
