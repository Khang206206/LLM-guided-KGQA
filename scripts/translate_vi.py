"""Translate 500 sampled test questions per dataset into Vietnamese using Qwen2.5-7B-Instruct-AWQ.

Reads:
    $KGQA_DATA_DIR/processed/<dataset>/test.jsonl
    $KGQA_DATA_DIR/processed/<dataset>/kb.tsv
    (optional cross-check) $KGQA_OUTPUT_DIR/llm_only/<dataset>/predictions.jsonl
Writes:
    $KGQA_DATA_DIR/processed/<dataset>-vi/test.jsonl
    $KGQA_DATA_DIR/processed/<dataset>-vi/kb.tsv
    $KGQA_OUTPUT_DIR/translate_vi/<dataset>/log.jsonl
"""
import argparse
import json
import random
import re
import shutil
from dataclasses import replace

from kgqa.config import load_config
from kgqa.data.qa import QAExample, load_qa, save_qa
from kgqa.planner import build_planner, cli_overrides
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR, REPO_ROOT

DEFAULT_DATASETS = ["pq-mix", "pql-mix", "metaqa-1hop", "metaqa-2hop", "metaqa-3hop"]
_VI_DIACRITIC = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)


_LABEL = re.compile(
    r"^(?:(?:sure[,!.]?\s*)?here(?:'s| is) (?:the )?)?"
    r"(?:vietnamese(?: question| translation)?|translation|bản dịch|câu hỏi(?: tiếng việt)?)\s*:\s*",
    re.IGNORECASE,
)


def clean_reply(text: str) -> str:
    """Pick the question line out of an LLM reply, dropping preambles, labels and quotes."""
    lines = [_LABEL.sub("", line.strip()) for line in text.strip().splitlines()]
    lines = [line for line in lines if line and not line.endswith(":")]
    # A chatty preamble is usually English, so prefer the first line with Vietnamese diacritics.
    s = next((line for line in lines if _VI_DIACRITIC.search(line)), lines[0] if lines else "")
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ('"', "'"):
        s = s[1:-1].strip()
    return s


def check_translation(question_en: str, question_vi: str, topic_entity: str) -> list[str]:
    """Return list of validation problems; empty list means the translation is valid."""
    problems: list[str] = []
    q_vi = question_vi.strip()
    if not q_vi:
        problems.append("empty")
        return problems
    if topic_entity not in q_vi:
        problems.append("missing_topic_entity")
    if q_vi.lower() == question_en.strip().lower():
        problems.append("unchanged_english")
    if not _VI_DIACRITIC.search(q_vi):
        problems.append("no_vietnamese_diacritics")
    return problems


def sample_test_examples(dataset: str, sample_size: int, seed: int) -> list[QAExample]:
    """Sample test questions identically to run_llm_only.py and cross-check IDs if predictions exist."""
    examples = load_qa(DATA_DIR / "processed" / dataset / "test.jsonl")
    if sample_size and sample_size < len(examples):
        examples = random.Random(seed).sample(examples, sample_size)

    pred_path = OUTPUT_DIR / "llm_only" / dataset / "predictions.jsonl"
    if pred_path.exists():
        pred_ids = [json.loads(line)["id"] for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        sampled_ids = [ex.id for ex in examples]
        if pred_ids != sampled_ids:
            raise ValueError(f"Sampled IDs for {dataset} do not match {pred_path} ({len(sampled_ids)} vs {len(pred_ids)})")
    return examples


def main(args: argparse.Namespace) -> None:
    cfg = load_config(args.config, **cli_overrides(args))
    cfg["temperature"] = 0.0
    template = (REPO_ROOT / args.prompt).read_text(encoding="utf-8")
    llm = build_planner(cfg)

    for dataset in args.datasets:
        examples = sample_test_examples(dataset, args.sample, args.seed)
        results: dict[str, dict] = {}
        pending = list(examples)

        for attempt in range(1, args.max_retries + 2):
            if not pending:
                break
            prompts = [template.format(topic_entity=ex.topic_entity, question=ex.question) for ex in pending]
            if attempt > 1:
                # temperature is 0, so the same prompt would give the same reply: say what was wrong.
                prompts = [
                    f"A previous translation was rejected: {', '.join(results[ex.id]['problems'])}. Fix this.\n\n{p}"
                    for ex, p in zip(pending, prompts)
                ]
            replies = llm.generate(prompts)

            next_pending: list[QAExample] = []
            for ex, raw in zip(pending, replies):
                q_vi = clean_reply(raw)
                problems = check_translation(ex.question, q_vi, ex.topic_entity)
                ok = len(problems) == 0
                results[ex.id] = {
                    "id": ex.id,
                    "question_en": ex.question,
                    "question_vi": q_vi,
                    "ok": ok,
                    "attempts": attempt,
                    "problems": problems,
                }
                if not ok:
                    next_pending.append(ex)
            pending = next_pending

        vi_examples = [replace(ex, question=results[ex.id]["question_vi"]) for ex in examples]
        vi_dir = DATA_DIR / "processed" / f"{dataset}-vi"
        save_qa(vi_examples, vi_dir / "test.jsonl")

        kb_src = DATA_DIR / "processed" / dataset / "kb.tsv"
        if kb_src.exists():
            shutil.copy2(kb_src, vi_dir / "kb.tsv")

        log_path = OUTPUT_DIR / "translate_vi" / dataset / "log.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(results[ex.id], ensure_ascii=False) + "\n")

        n_ok = sum(1 for r in results.values() if r["ok"])
        print(f"[{dataset}] translated={len(examples)} ok={n_ok}/{len(examples)} ({n_ok / max(len(examples), 1):.1%}) -> {vi_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/planner/qwen2.5-7b-awq.yaml")
    ap.add_argument("--prompt", default="prompts/translate_vi.txt")
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--sample", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], default=None)
    ap.add_argument("--tp", type=int, default=None)
    main(ap.parse_args())
