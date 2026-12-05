"""LLM-only baseline: the LLM answers from its own knowledge, without the KG.

Gives the lower bound that any KG-based method must beat, and doubles as the T4 throughput test.
"""
import json
import re

from ..data.qa import QAExample


def parse_answers(text: str) -> list[str]:
    """First JSON list in the reply; otherwise one answer per line / comma. Order preserved, duplicates dropped."""
    items: list[str] = []
    match = re.search(r"\[.*?\]", text, flags=re.S)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, list):
                items = [str(x) for x in parsed]
        except json.JSONDecodeError:
            pass
    if not items:
        first = text.strip().splitlines()[0] if text.strip() else ""
        items = re.split(r",|;|\band\b", first)
    cleaned = [re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", x).strip().strip('"\'').strip() for x in items]
    return list(dict.fromkeys(x for x in cleaned if x))


def build_prompts(examples: list[QAExample], template: str) -> list[str]:
    return [template.format(question=ex.question) for ex in examples]


def to_predictions(examples: list[QAExample], replies: list[str]) -> list[dict]:
    """One record per question in the evaluate.py format; the raw reply is kept for error analysis."""
    out = []
    for ex, reply in zip(examples, replies):
        answers = parse_answers(reply)
        out.append({"id": ex.id, "ranked": answers, "predicted": answers, "raw": reply})
    return out
