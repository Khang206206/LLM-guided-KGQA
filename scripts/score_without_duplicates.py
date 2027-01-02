"""Re-score saved test predictions on the test questions that do not overlap with the train split.

Two subsets are scored next to the full test set:
    no duplicates   the question text does not occur, word for word, in train
    unseen path     no train question has the same topic entity and gold path (needs gold paths: PQ and PQL only)

Only the scoring changes: the agents are not retrained. Reads
    $KGQA_OUTPUT_DIR/agent/<dataset>/<method>/seed<seed>/predictions_test_<dataset>.jsonl
and prints the mean and sample standard deviation over seeds, for each subset.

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


def drop_seen_paths(test: list[QAExample], train: list[QAExample]) -> list[QAExample]:
    """Keep the test questions whose topic entity and gold path do not occur together in the train split."""
    seen = {(ex.topic_entity, tuple(ex.gold_path)) for ex in train if ex.gold_path}
    return [ex for ex in test if ex.gold_path and (ex.topic_entity, tuple(ex.gold_path)) not in seen]


def load_predictions(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(line) for line in f if line.strip())}


def mean_sd(values: list[float]) -> str:
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{100 * statistics.mean(values):.2f} ± {100 * sd:.2f}"


def main(args) -> None:
    splits = DATA_DIR / "processed" / args.dataset
    test = load_qa(splits / "test.jsonl")
    train = load_qa(splits / "train.jsonl")
    subsets = {"all": test, "no duplicates": drop_duplicates(test, train), "unseen path": drop_seen_paths(test, train)}
    subsets = {name: examples for name, examples in subsets.items() if examples}
    print(f"{args.dataset}: " + ", ".join(f"{name} {len(examples)}" for name, examples in subsets.items()) + "\n")

    root = OUTPUT_DIR / "agent" / args.dataset
    methods = args.methods or sorted(p.name for p in root.glob("*") if p.is_dir())
    header = ["Method", "Seeds"] + [f"{metric}, {name}" for metric in ("Hits@1", "F1") for name in subsets]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for method in methods:
        files = sorted((root / method).glob(f"seed*/predictions_test_{args.dataset}.jsonl"))
        if not files:
            raise SystemExit(f"no test predictions in {root / method}")
        preds = [load_predictions(f) for f in files]
        cells = [mean_sd([evaluate(p, examples)[metric] for p in preds])
                 for metric in ("hits@1", "f1") for examples in subsets.values()]
        print(f"| {method} | {len(files)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="pql-mix")
    ap.add_argument("--methods", nargs="*", help="default: every method folder found for the dataset")
    main(ap.parse_args())
