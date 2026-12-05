"""Run the LLM planner once over a split and cache sub-questions.

Output: $KGQA_OUTPUT_DIR/planner/<dataset>/subq_<split>.jsonl, one line per question:
{"id", "subquestions": [...], "relations": [best-matching KG relation per sub-q], "scores": [...], "retries": int}
Resumable: ids already in the output file are skipped (Colab sessions die).
"""
import argparse
import json
import time

from tqdm import tqdm

from kgqa.config import load_config
from kgqa.data.kg import KnowledgeGraph, relation_to_text
from kgqa.data.qa import load_qa
from kgqa.encoders import TextEncoder
from kgqa.planner import align_subquestions, build_planner, cli_overrides, parse_subquestions
from kgqa.utils.gpu import gpu_info
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR, REPO_ROOT


def main(args) -> None:
    cfg = load_config(args.config, **cli_overrides(args))
    ds_dir = DATA_DIR / "processed" / args.dataset
    out_path = OUTPUT_DIR / "planner" / args.dataset / f"subq_{args.split}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        with out_path.open(encoding="utf-8") as f:
            done = {json.loads(l)["id"] for l in f if l.strip()}
    all_examples = load_qa(ds_dir / f"{args.split}.jsonl")
    examples = [ex for ex in all_examples if ex.id not in done]
    if args.limit:
        examples = examples[: args.limit]

    kg = KnowledgeGraph.from_tsv(ds_dir / "kb.tsv", add_inverse=True)
    relations = kg.relations
    rel_texts = [relation_to_text(r) for r in relations]
    rel_list = ", ".join(sorted({relation_to_text(r) for r in relations if not r.endswith("_inv")}))
    prompt = (REPO_ROOT / cfg["prompt"]).read_text(encoding="utf-8")
    reprompt = (REPO_ROOT / cfg["redecompose_prompt"]).read_text(encoding="utf-8")
    tau = cfg["tau"]

    planner, encoder = build_planner(cfg), TextEncoder(cfg["encoder"])
    started = time.perf_counter()

    def unmatched(sq: list[str]) -> list[str]:
        return align_subquestions(sq, rel_texts, encoder, tau)[2] if sq else ["(empty)"]

    bs = cfg.get("batch_size", 64)
    with out_path.open("a", encoding="utf-8") as f:
        for i in tqdm(range(0, len(examples), bs), desc=f"plan {args.dataset}/{args.split}"):
            batch = examples[i : i + bs]
            replies = planner.generate([
                prompt.format(topic_entity=ex.topic_entity, relations=rel_list, question=ex.question) for ex in batch
            ])
            results = [parse_subquestions(r) for r in replies]
            retries = [0] * len(batch)
            for _ in range(cfg.get("max_retries", 2)):
                bad = {j: unmatched(sq) for j, sq in enumerate(results)}
                bad = {j: u for j, u in bad.items() if u}
                if not bad:
                    break
                prompts = [
                    reprompt.format(unmatched=bad[j], relations=rel_list,
                                    topic_entity=batch[j].topic_entity, question=batch[j].question)
                    for j in bad
                ]
                for j, reply in zip(bad, planner.generate(prompts)):
                    results[j] = parse_subquestions(reply) or results[j]
                    retries[j] += 1
            for ex, sq, n in zip(batch, results, retries):
                idx, scores, _ = align_subquestions(sq, rel_texts, encoder, tau)
                f.write(json.dumps({"id": ex.id, "subquestions": sq, "relations": [relations[k] for k in idx],
                                    "scores": [round(s, 4) for s in scores], "retries": n}, ensure_ascii=False) + "\n")
            f.flush()
    print("wrote", out_path)
    if examples:  # throughput -> estimate for the whole split (decides full run vs. sub-sampling)
        per_q = (time.perf_counter() - started) / len(examples)
        print(f"{per_q:.3f}s/question (incl. re-decomposition) -> full {args.split} split "
              f"({len(all_examples)} q) ~ {per_q * len(all_examples) / 3600:.1f} h | GPU: {gpu_info()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/planner/qwen2.5-7b-awq.yaml")
    ap.add_argument("--dataset", required=True, help="e.g. metaqa-3hop, pq-mix")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], help="override the config's backend")
    ap.add_argument("--tp", type=int, help="vLLM tensor_parallel_size (2 on Kaggle T4 x2)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N questions")
    main(ap.parse_args())
