"""Unified QA format shared by all datasets: one JSON object per line.

{"id": str, "question": str, "topic_entity": str, "answers": [str], "hops": int,
 "gold_path": [relation, ...] | null}
"""
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class QAExample:
    id: str
    question: str
    topic_entity: str
    answers: list[str]
    hops: int
    gold_path: list[str] | None = field(default=None)


def save_qa(examples: list[QAExample], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(asdict(ex), ensure_ascii=False) + "\n")


def load_qa(path: str | Path) -> list[QAExample]:
    with open(path, encoding="utf-8") as f:
        return [QAExample(**json.loads(line)) for line in f if line.strip()]
