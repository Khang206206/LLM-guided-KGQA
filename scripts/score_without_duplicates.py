"""Re-score saved test predictions without the test questions that also appear, word for word, in the train split.

Only the scoring changes: the agents are not retrained. Reads
    $KGQA_OUTPUT_DIR/agent/<dataset>/<method>/seed<seed>/predictions_test_<dataset>.jsonl
and prints the mean and sample standard deviation over seeds, on all test questions and without the duplicates.

Example:
    python scripts/score_without_duplicates.py --dataset pql-mix
"""
import argparse
import json
import statistics
from pathlib import Path

from kgqa.data.qa import QAExample, load_qa
from kgqa.metrics import evaluate
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR


def drop_duplicates(test: list[QAExample], train: list[QAExample]) -> list[QAExample]:
    """Keep the test questions whose text does not occur in the train split."""
    seen = {ex.question for ex in train}
    return [ex for ex in test if ex.question not in seen]


def load_predictions(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def mean_sd(values: list[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{100 * statistics.mean(values):.2f} ± {100 * sd:.2f}"


def main(args) -> None:
    splits = DATA_DIR / "processed" / args.dataset
    test = load_qa(splits / "test.jsonl")
    kept = drop_duplicates(test, load_qa(splits / "train.jsonl"))
    print(f"{args.dataset}: {len(test)} test questions, {len(test) - len(kept)} also in train, {len(kept)} kept\n")

    root = OUTPUT_DIR / "agent" / args.dataset
    methods = args.methods or sorted(p.name for p in root.glob("*") if p.is_dir())
    print("| Method | Seeds | Hits@1, all | Hits@1, no duplicates | F1, all | F1, no duplicates |")
    print("|---|---|---|---|---|---|")
    for method in methods:
        files = sorted((root / method).glob(f"seed*/predictions_test_{args.dataset}.jsonl"))
        if not files:
            raise SystemExit(f"no test predictions in {root / method}")
        preds = [load_predictions(f) for f in files]
        cells = [mean_sd([evaluate(p, examples)[metric] for p in preds])
                 for metric in ("hits@1", "f1") for examples in (test, kept)]
        print(f"| {method} | {len(files)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pql-mix")
    ap.add_argument("--methods", nargs="*", help="default: every method folder found for the dataset")
    main(ap.parse_args())
