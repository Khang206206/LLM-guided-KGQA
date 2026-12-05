"""Append evaluation results to one shared CSV ($KGQA_OUTPUT_DIR/results.csv) for the final report tables."""
import csv
from datetime import datetime, timezone
from pathlib import Path

from .utils.paths import OUTPUT_DIR

FIELDS = ["timestamp", "method", "dataset", "split", "subset", "n", "hits@1", "f1", "notes"]


def log_result(method: str, dataset: str, split: str, metrics: dict, notes: str = "", path: str | Path | None = None) -> Path:
    """Write one row for the overall score and one per hop (subset = 'all' | '1hop' | ...)."""
    path = Path(path) if path else OUTPUT_DIR / "results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    rows = [("all", metrics)] + list(metrics.get("by_hop", {}).items())
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for subset, m in rows:
            writer.writerow({"timestamp": stamp, "method": method, "dataset": dataset, "split": split, "subset": subset,
                             "n": m["n"], "hits@1": round(m["hits@1"], 4), "f1": round(m["f1"], 4), "notes": notes})
    return path
