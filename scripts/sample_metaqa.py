"""Build processed/metaqa-30k/: a train subsample of MetaQA with the full official test set.

MetaQA questions come from a few hundred templates (the question with the topic entity replaced by <E>),
so a random subsample would under-cover the rare ones. We sample per template instead:
  1. every template keeps min(size, --floor) questions (rare templates are covered, tiny ones taken whole);
  2. the rest of the per-hop budget is shared in proportion to each template's remaining size
     (largest remainder), so the template mix stays close to the original and the budget is hit exactly.

Output (same unified format as metaqa-{k}hop; ids are the original ids so every row can be traced back):
  train.jsonl  --per-hop questions from each of the 1/2/3-hop train sets (default 30000 each)
  dev.jsonl    --dev-per-hop random questions from each dev set (default 1000), for fast checkpoint selection
  test.jsonl   the complete official test sets of all three hops (never subsampled)
  kb.tsv       the shared MetaQA KB
  sampling.json  parameters and per-hop / per-template counts, for the report
"""
import argparse
import json
import random
import shutil
from collections import defaultdict

from kgqa.data.qa import QAExample, load_qa, save_qa
from kgqa.utils.paths import DATA_DIR

HOPS = (1, 2, 3)


def template_of(ex: QAExample) -> str:
    return ex.question.replace(ex.topic_entity, "<E>")


def allocate(sizes: dict[str, int], budget: int, floor: int) -> dict[str, int]:
    """Per-template quota: min(size, floor) each, remainder split proportionally to the spare size."""
    if budget > sum(sizes.values()):
        raise ValueError(f"budget {budget} exceeds the {sum(sizes.values())} available questions")
    base = {t: min(n, floor) for t, n in sizes.items()}
    spare = {t: sizes[t] - base[t] for t in sizes}
    rest = budget - sum(base.values())
    if rest < 0:
        raise ValueError(f"floor={floor} needs {sum(base.values())} questions, more than the budget {budget}")
    total_spare = sum(spare.values())
    exact = {t: rest * s / total_spare if total_spare else 0.0 for t, s in spare.items()}
    quota = {t: base[t] + int(exact[t]) for t in sizes}
    missing = budget - sum(quota.values())
    # ties broken by template text so the result is deterministic
    for t in sorted(sizes, key=lambda t: (-(exact[t] - int(exact[t])), t))[:missing]:
        quota[t] += 1
    return quota


def sample_train(examples: list[QAExample], budget: int, floor: int, rng: random.Random) -> list[QAExample]:
    """Pick `budget` questions per the template quotas; keeps the original order."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, ex in enumerate(examples):
        groups[template_of(ex)].append(i)
    quota = allocate({t: len(ix) for t, ix in groups.items()}, budget, floor)
    chosen: list[int] = []
    for t in sorted(groups):
        chosen += rng.sample(groups[t], quota[t])
    return [examples[i] for i in sorted(chosen)]


def main(args) -> None:
    src = DATA_DIR / "processed"
    out = DATA_DIR / "processed" / args.name
    kbs = [(src / f"metaqa-{k}hop" / "kb.tsv").read_bytes() for k in HOPS]
    assert kbs[0] == kbs[1] == kbs[2], "the three MetaQA subsets are expected to share one KB"

    train, dev, test, stats = [], [], [], {}
    for k in HOPS:
        rng = random.Random(f"{args.seed}-{k}")  # one stream per hop, independent of the other hops
        tr = load_qa(src / f"metaqa-{k}hop" / "train.jsonl")
        picked = sample_train(tr, args.per_hop, args.floor, rng)
        dv = load_qa(src / f"metaqa-{k}hop" / "dev.jsonl")
        dv_ids = sorted(rng.sample(range(len(dv)), args.dev_per_hop))
        te = load_qa(src / f"metaqa-{k}hop" / "test.jsonl")
        train += picked
        dev += [dv[i] for i in dv_ids]
        test += te
        n_templates = len({template_of(e) for e in tr})
        stats[f"{k}hop"] = {
            "train_source": len(tr), "train_sampled": len(picked), "templates": n_templates,
            "templates_covered": len({template_of(e) for e in picked}),
            "dev_source": len(dv), "dev_sampled": len(dv_ids), "test": len(te),
        }
        print(f"{k}-hop: train {len(tr)} -> {len(picked)} ({len(picked) / len(tr):.0%}), "
              f"templates {stats[f'{k}hop']['templates_covered']}/{n_templates}, "
              f"dev {len(dv)} -> {len(dv_ids)}, test {len(te)}")

    for name, exs in (("train", train), ("dev", dev), ("test", test)):
        save_qa(exs, out / f"{name}.jsonl")
    shutil.copyfile(src / "metaqa-3hop" / "kb.tsv", out / "kb.tsv")
    meta = {"seed": args.seed, "per_hop": args.per_hop, "floor": args.floor, "dev_per_hop": args.dev_per_hop,
            "hops": stats, "totals": {"train": len(train), "dev": len(dev), "test": len(test)}}
    (out / "sampling.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out}: train={len(train)} dev={len(dev)} test={len(test)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="metaqa-30k", help="output folder under data/processed/")
    ap.add_argument("--per-hop", type=int, default=30000, help="train questions kept per hop")
    ap.add_argument("--dev-per-hop", type=int, default=1000)
    ap.add_argument("--floor", type=int, default=50, help="minimum questions kept per template (or all, if fewer)")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
