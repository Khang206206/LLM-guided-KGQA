"""Compute planner quality statistics from subq_<split>.jsonl outputs (plan T4 / Table 3 & Table 4).

Metrics computed per dataset:
    - valid_rate:        share of questions with valid=True (passed KG-alignment check)
    - hop_match_rate:    share of questions whose plan length equals ex.hops
    - exact_answer_rate: share of questions where walking the planned relations from topic_entity
                         on the KG yields the exact gold answer set (after entity normalization)
    - answer_hit_rate:   share of questions where walking the planned relations reaches >= 1 gold answer
    - answer_f1:         mean F1 between reached entity set and gold answer set
    - mean_retries:      average number of re-decomposition retries per question
    - retry_rate:        share of questions requiring >= 1 retry

Example:
    python scripts/planner_stats.py \
        --datasets metaqa-1hop metaqa-1hop-vi metaqa-2hop metaqa-2hop-vi metaqa-3hop metaqa-3hop-vi \
        --split test --align-pairs \
        --out-md outputs/planner/planner_test_en_vi.md
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from kgqa.data.kg import KnowledgeGraph
from kgqa.data.qa import load_qa
from kgqa.metrics import f1 as set_f1
from kgqa.metrics import normalize
from kgqa.planner.alignment import follow_path
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR


def _resolve_dataset_dir(dataset: str, data_dir: Path, output_dir: Path) -> Path:
    primary = data_dir / "processed" / dataset
    if (primary / "kb.tsv").exists():
        return primary
    vi_fallback = output_dir / "processed_vi" / dataset
    if (vi_fallback / "kb.tsv").exists():
        return vi_fallback
    return primary


def load_plan_rows(plan_path: str | Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    with open(plan_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r
    return rows


def compute_planner_stats(
    plan_path: str | Path,
    qa_path: str | Path,
    kb_path: str | Path,
    allowed_ids: set[str] | None = None,
) -> dict:
    """Compute planner validity, hop match, KG answer reachability, and retry stats."""
    plans = load_plan_rows(plan_path)
    all_examples = load_qa(qa_path)
    if allowed_ids is not None:
        examples = [ex for ex in all_examples if ex.id in allowed_ids]
    else:
        # Restrict to planned questions when plans are a subset (e.g. 500 sampled test questions)
        examples = [ex for ex in all_examples if ex.id in plans]
    if not examples:
        raise ValueError(f"No matching QA examples for {plan_path} and {qa_path}")

    kg = KnowledgeGraph.from_tsv(kb_path, add_inverse=True)

    n = len(examples)
    n_planned = 0
    n_valid = 0
    n_hop_match = 0
    n_exact_ans = 0
    n_hit_ans = 0
    f1_sum = 0.0
    retries_sum = 0
    n_retried = 0
    n_gold_total = 0
    n_gold_match = 0
    problem_counts: Counter[str] = Counter()

    for ex in examples:
        row = plans.get(ex.id)
        if row is None:
            continue
        n_planned += 1
        rels = row.get("relations") or []
        valid = bool(row.get("valid") is True)
        retries = int(row.get("retries", 0))
        n_valid += int(valid)
        n_hop_match += int(len(rels) == ex.hops)
        retries_sum += retries
        n_retried += int(retries > 0)

        for prob in row.get("problems") or []:
            tag = str(prob).split(":")[0].strip()
            problem_counts[tag] += 1

        reached_ids = follow_path(kg, ex.topic_entity, rels) if rels else set()
        reached_names = [kg.id2entity[i] for i in reached_ids]
        reached_norm = {normalize(name) for name in reached_names}
        gold_norm = {normalize(a) for a in ex.answers}

        if reached_norm and reached_norm == gold_norm:
            n_exact_ans += 1
        if reached_norm & gold_norm:
            n_hit_ans += 1
        f1_sum += set_f1(reached_names, ex.answers)

        if ex.gold_path is not None:
            n_gold_total += 1
            if rels == ex.gold_path:
                n_gold_match += 1

    out = {
        "n": n,
        "planned": n_planned,
        "valid_rate": n_valid / n,
        "hop_match_rate": n_hop_match / n,
        "exact_answer_rate": n_exact_ans / n,
        "answer_hit_rate": n_hit_ans / n,
        "answer_f1": f1_sum / n,
        "mean_retries": retries_sum / max(1, n_planned),
        "retry_rate": n_retried / max(1, n_planned),
        "top_problems": dict(problem_counts.most_common(5)),
    }
    if n_gold_total > 0:
        out["gold_path_match_rate"] = n_gold_match / n_gold_total
    return out


def format_markdown_table(rows: list[tuple[str, dict]]) -> str:
    """Format a list of (dataset_name, stats_dict) into a Markdown table for the report."""
    header = (
        "| Dataset | n | Valid (%) | Hop Match (%) | Exact Answer Set (%) | Answer Hit (%) | "
        "Answer F1 (%) | Mean Retries | Retry Rate (%) |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    lines = [header, sep]
    for ds, s in rows:
        lines.append(
            f"| {ds} | {s['n']} | {s['valid_rate'] * 100:.2f} | {s['hop_match_rate'] * 100:.2f} | "
            f"{s['exact_answer_rate'] * 100:.2f} | {s['answer_hit_rate'] * 100:.2f} | "
            f"{s['answer_f1'] * 100:.2f} | {s['mean_retries']:.3f} | {s['retry_rate'] * 100:.2f} |"
        )
    return "\n".join(lines) + "\n"


def run_stats(
    datasets: list[str],
    split: str = "test",
    align_pairs: bool = False,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    out_md: str | Path | None = None,
    out_json: str | Path | None = None,
) -> tuple[list[tuple[str, dict]], str]:
    data_dir = Path(data_dir) if data_dir is not None else DATA_DIR
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR

    # Optional: intersect IDs across (<ds>, <ds>-vi) pairs so EN and VI are evaluated on the exact same IDs
    shared_ids_map: dict[str, set[str]] = {}
    if align_pairs:
        ds_set = set(datasets)
        for ds in datasets:
            if ds.endswith("-vi"):
                base = ds[:-3]
                if base in ds_set:
                    en_plan = output_dir / "planner" / base / f"subq_{split}.jsonl"
                    vi_plan = output_dir / "planner" / ds / f"subq_{split}.jsonl"
                    if en_plan.exists() and vi_plan.exists():
                        shared = set(load_plan_rows(en_plan)) & set(load_plan_rows(vi_plan))
                        shared_ids_map[base] = shared
                        shared_ids_map[ds] = shared

    results: list[tuple[str, dict]] = []
    for ds in datasets:
        plan_path = output_dir / "planner" / ds / f"subq_{split}.jsonl"
        ds_dir = _resolve_dataset_dir(ds, data_dir, output_dir)
        stats = compute_planner_stats(
            plan_path=plan_path,
            qa_path=ds_dir / f"{split}.jsonl",
            kb_path=ds_dir / "kb.tsv",
            allowed_ids=shared_ids_map.get(ds),
        )
        results.append((ds, stats))

    md = format_markdown_table(results)
    if out_md:
        p = Path(out_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(dict(results), indent=2, ensure_ascii=False), encoding="utf-8")
    return results, md


def main(args: argparse.Namespace) -> None:
    _, md = run_stats(
        datasets=args.datasets,
        split=args.split,
        align_pairs=args.align_pairs,
        out_md=args.out_md,
        out_json=args.out_json,
    )
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Compute LLM planner statistics (validity, hop match, answer accuracy, retries).")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["metaqa-1hop", "metaqa-1hop-vi", "metaqa-2hop", "metaqa-2hop-vi", "metaqa-3hop", "metaqa-3hop-vi"],
        help="Datasets to summarize",
    )
    ap.add_argument("--split", default="test", help="Split name matching subq_<split>.jsonl (default: test)")
    ap.add_argument("--align-pairs", action="store_true", help="Restrict <ds> and <ds>-vi pairs to their exact shared question IDs")
    ap.add_argument("--out-md", default=None, help="Optional path to save Markdown summary table")
    ap.add_argument("--out-json", default=None, help="Optional path to save JSON stats")
    main(ap.parse_args())
