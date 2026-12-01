"""Convert raw MetaQA (vanilla) to the unified format: processed/metaqa-{k}hop/ and processed/metaqa-mix/."""
import argparse
import re
from pathlib import Path

from kgqa.config import load_config
from kgqa.data.kg import write_triples
from kgqa.data.qa import QAExample, save_qa

TOPIC = re.compile(r"\[(.+?)\]")
# Official vanilla split sizes (Zhang et al., 2018) — guards against a bad mirror/partial download
EXPECTED = {1: (96106, 9992, 9947), 2: (118980, 14872, 14872), 3: (114196, 14274, 14274)}


def read_kb(path: Path) -> list[tuple[str, str, str]]:
    triples = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3:
            triples.append(tuple(parts))
    return list(dict.fromkeys(triples))


def read_split(path: Path, hops: int, prefix: str) -> list[QAExample]:
    """'what movies are about [ginger rogers] \\t Top Hat|Kitty Foyle'"""
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for i, line in enumerate(lines):
        question, answers = line.split("\t")
        topic = TOPIC.search(question).group(1)
        out.append(QAExample(id=f"{prefix}-{i}", question=TOPIC.sub(r"\1", question), topic_entity=topic,
                             answers=answers.split("|"), hops=hops))
    return out


def main(cfg_path: str) -> None:
    cfg = load_config(cfg_path)
    raw, out = Path(cfg["raw_dir"]), Path(cfg["processed_dir"])
    kb = read_kb(raw / "kb.txt")
    mix = {"train": [], "dev": [], "test": []}
    for k in cfg["hops"]:
        name = f"metaqa-{k}hop"
        write_triples(kb, out / name / "kb.tsv")
        sizes = []
        for split in mix:
            exs = read_split(raw / f"{k}-hop" / "vanilla" / f"qa_{split}.txt", k, f"{name}-{split}")
            save_qa(exs, out / name / f"{split}.jsonl")
            mix[split] += exs
            sizes.append(len(exs))
        flag = "" if tuple(sizes) == EXPECTED.get(k) else f"  WARNING: expected {EXPECTED.get(k)}"
        print(f"{name}: kb={len(kb)} train/dev/test={tuple(sizes)}{flag}")
    write_triples(kb, out / "metaqa-mix" / "kb.tsv")
    for split, exs in mix.items():
        save_qa(exs, out / "metaqa-mix" / f"{split}.jsonl")
    print("metaqa-mix:", {s: len(e) for s, e in mix.items()})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data/metaqa.yaml")
    main(ap.parse_args().config)
