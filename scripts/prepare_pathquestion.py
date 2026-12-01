"""Convert raw PathQuestion files to the unified format: processed/<subset>/{kb.tsv,train,dev,test.jsonl}."""
import argparse
import random
from pathlib import Path

from kgqa.config import load_config
from kgqa.data.kg import read_triples, write_triples
from kgqa.data.qa import QAExample, save_qa


def parse_line(line: str, idx: str) -> QAExample:
    """'question \\t ans(alt1/alt2/) \\t e0#r1#e1#r2#e2#<end>#ans'"""
    question, answer, path = line.strip().split("\t")
    main, _, alts = answer.partition("(")
    answers = list(dict.fromkeys([main.strip()] + [a for a in alts.rstrip(")").split("/") if a]))
    toks = path.split("#")
    hop_toks = toks[: toks.index("<end>")] if "<end>" in toks else toks
    relations = hop_toks[1::2]
    return QAExample(id=idx, question=question.strip(), topic_entity=toks[0], answers=answers,
                     hops=len(relations), gold_path=relations)


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    raw, out = Path(cfg["raw_dir"]), Path(cfg["processed_dir"])
    rng = random.Random(cfg["seed"])
    tr, dv, _ = cfg["split"]
    splits_by_subset, kb_by_subset = {}, {}

    for name, files in cfg["subsets"].items():
        lines = [l for l in (raw / files["questions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
        examples = [parse_line(l, f"{name}-{i}") for i, l in enumerate(lines)]
        rng.shuffle(examples)
        a, b = int(tr * len(examples)), int((tr + dv) * len(examples))
        splits_by_subset[name] = {"train": examples[:a], "dev": examples[a:b], "test": examples[b:]}
        kb_by_subset[name] = read_triples(raw / files["kb"])

    groups = {n: [n] for n in cfg["subsets"]} | cfg.get("mixes", {})
    for name, members in groups.items():
        kb = list(dict.fromkeys(t for m in members for t in kb_by_subset[m]))
        write_triples(kb, out / name / "kb.tsv")
        for split in ("train", "dev", "test"):
            save_qa([ex for m in members for ex in splits_by_subset[m][split]], out / name / f"{split}.jsonl")
        sizes = {s: sum(len(splits_by_subset[m][s]) for m in members) for s in ("train", "dev", "test")}
        print(f"{name}: kb={len(kb)} {sizes}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/pathquestion.yaml")
    main(ap.parse_args().config)
