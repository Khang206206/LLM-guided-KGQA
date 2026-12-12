"""Compute dataset & KG statistics and export Markdown + LaTeX tables.

Stats per dataset in $KGQA_DATA_DIR/processed/<dataset>/:
- Split counts: train / dev / test
- KG counts: entities, raw relations (x2 with _inv), raw triples (x2 with _inv)
- Hop distribution (counts per hop)
- Answers per question: median and max
- Unique question templates (replacing topic_entity with <E>)

Usage:
    python scripts/data_stats.py --datasets pq-mix pql-mix metaqa-30k
"""
import argparse
import statistics
from collections import Counter
from pathlib import Path

from kgqa.data.kg import read_triples
from kgqa.data.qa import QAExample, load_qa
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR

DEFAULT_DATASETS = ["pq-mix", "pql-mix", "metaqa-1hop", "metaqa-2hop", "metaqa-3hop", "metaqa-30k"]


def question_template(question: str, topic_entity: str) -> str:
    """Replace the first occurrence of topic_entity with <E> to identify question templates."""
    return question.replace(topic_entity, "<E>", 1) if topic_entity in question else question


def compute_dataset_stats(dataset_dir: Path) -> dict:
    """Compute QA and KG statistics for one processed dataset directory."""
    splits: dict[str, list[QAExample]] = {}
    for split in ("train", "dev", "test"):
        p = dataset_dir / f"{split}.jsonl"
        splits[split] = load_qa(p) if p.exists() else []

    all_qa = splits["train"] + splits["dev"] + splits["test"]
    hop_counts = Counter(ex.hops for ex in all_qa)
    ans_counts = [len(ex.answers) for ex in all_qa] or [0]
    templates = {question_template(ex.question, ex.topic_entity) for ex in all_qa}

    kb_path = dataset_dir / "kb.tsv"
    triples = read_triples(kb_path) if kb_path.exists() else []
    entities = {h for h, _, _ in triples} | {t for _, _, t in triples}
    relations = {r for _, r, _ in triples}

    return {
        "dataset": dataset_dir.name,
        "train": len(splits["train"]),
        "dev": len(splits["dev"]),
        "test": len(splits["test"]),
        "entities": len(entities),
        "relations": len(relations),
        "triples": len(triples),
        "hops": dict(sorted(hop_counts.items())),
        "ans_median": statistics.median(ans_counts),
        "ans_max": max(ans_counts),
        "templates": len(templates),
    }


def format_markdown(rows: list[dict]) -> str:
    """Render dataset statistics as a GitHub-flavored Markdown table."""
    header = "| Dataset | Train | Dev | Test | Entities | Relations | Triples | Hops | Ans (med/max) | Templates |"
    sep = "|---|---:|---:|---:|---:|---:|---:|---|---:|---:|"
    lines = [header, sep]
    for r in rows:
        hops_str = ", ".join(f"{k}H:{v}" for k, v in r["hops"].items()) or "-"
        ans_str = f"{r['ans_median']:g}/{r['ans_max']}"
        lines.append(
            f"| {r['dataset']} | {r['train']:,} | {r['dev']:,} | {r['test']:,} | "
            f"{r['entities']:,} | {r['relations']:,} | {r['triples']:,} | {hops_str} | {ans_str} | {r['templates']:,} |"
        )
    return "\n".join(lines)


def format_latex(rows: list[dict]) -> str:
    """Render dataset statistics as an ACL-style LaTeX booktabs table."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Dataset & Train & Dev & Test & $|E|$ & $|R|$ & Triples & Hops & Ans (med/max) & Templates \\",
        r"\midrule",
    ]
    for r in rows:
        ds = r["dataset"].replace("_", r"\_")
        hops_str = ", ".join(f"{k}H:{v:,}" for k, v in r["hops"].items()) or "-"
        ans_str = f"{r['ans_median']:g}/{r['ans_max']}"
        lines.append(
            f"{ds} & {r['train']:,} & {r['dev']:,} & {r['test']:,} & "
            f"{r['entities']:,} & {r['relations']:,} & {r['triples']:,} & {hops_str} & {ans_str} & {r['templates']:,} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\caption{Dataset and knowledge graph statistics (raw $|R|$ and triples; doubled when adding $\text{\_inv}$ edges).}",
        r"\label{tab:data_stats}",
        r"\end{table}",
    ])
    return "\n".join(lines)


def main(args: argparse.Namespace) -> None:
    rows = []
    for ds in args.datasets:
        ds_dir = DATA_DIR / "processed" / ds
        if not ds_dir.exists():
            print(f"[skip] {ds_dir} not found")
            continue
        rows.append(compute_dataset_stats(ds_dir))

    if not rows:
        raise FileNotFoundError(f"No processed datasets found under {DATA_DIR / 'processed'}")

    md = format_markdown(rows)
    tex = format_latex(rows)
    print(md)
    print("\n" + tex)

    out_dir = Path(args.out_dir) if args.out_dir else OUTPUT_DIR / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data_stats.md").write_text(md + "\n", encoding="utf-8")
    (out_dir / "data_stats.tex").write_text(tex + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_dir / 'data_stats.md'} and {out_dir / 'data_stats.tex'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out-dir", default=None)
    main(ap.parse_args())
