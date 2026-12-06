"""Run the LLM planner once over a split and cache the plans.

For each question the LLM gets the hop count (training data only, never at test time), a few worked examples,
and the candidate relations the KG offers at each hop; it answers one relation + one sub-question per hop.
Plans failing the KG check (see kgqa.planner.alignment) are sent back with the problems, up to max_retries.

Output: $KGQA_OUTPUT_DIR/planner/<dataset>/subq_<split>.jsonl, one line per question:
{"id", "subquestions": [...], "relations": [LLM-chosen relation per hop], "scores": [cos(sub-q, relation)],
 "retries": int, "valid": bool, "problems": [...]}
Resumable: ids already in the output file are skipped (Kaggle/Colab sessions die).
"""
import argparse
import json
import time

from tqdm import tqdm

from kgqa.config import load_config
from kgqa.data.kg import KnowledgeGraph
from kgqa.data.qa import load_qa
from kgqa.encoders import TextEncoder
from kgqa.planner import build_planner, candidate_relations, check_plan, cli_overrides, parse_plan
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
            rows = [json.loads(l) for l in f if l.strip()]
        if any("problems" not in r for r in rows):  # written by the old prompt (e.g. restored from /kaggle/input)
            old = out_path.with_suffix(".old.jsonl")
            out_path.replace(old)
            print(f"old-format plans moved to {old}; planning from scratch")
        else:
            done = {r["id"] for r in rows}
    all_examples = load_qa(ds_dir / f"{args.split}.jsonl")
    examples = [ex for ex in all_examples if ex.id not in done]
    if args.limit:
        examples = examples[: args.limit]

    kg = KnowledgeGraph.from_tsv(ds_dir / "kb.tsv", add_inverse=True)
    prompt = (REPO_ROOT / cfg["prompt"]).read_text(encoding="utf-8")
    reprompt = (REPO_ROOT / cfg["redecompose_prompt"]).read_text(encoding="utf-8")
    family = args.dataset.split("-")[0]
    fewshot = (REPO_ROOT / cfg["fewshot_dir"] / f"{family}.txt").read_text(encoding="utf-8").strip()
    tau = cfg["tau"]

    planner, encoder = build_planner(cfg), TextEncoder.from_config(cfg)
    started = time.perf_counter()

    def fill(template, ex, cands, plan=None, problems=()):
        return template.format(
            examples=fewshot, topic_entity=ex.topic_entity, question=ex.question, hops=ex.hops,
            candidates="\n".join(f"Hop {k + 1}: {', '.join(c)}" for k, c in enumerate(cands)),
            previous=json.dumps(plan, ensure_ascii=False), problems="\n".join(f"- {p}" for p in problems))

    bs = cfg.get("batch_size", 64)
    with out_path.open("a", encoding="utf-8") as f:
        for i in tqdm(range(0, len(examples), bs), desc=f"plan {args.dataset}/{args.split}"):
            batch = examples[i : i + bs]
            cands = [candidate_relations(kg, ex.topic_entity, ex.hops) for ex in batch]
            plans = [parse_plan(r) for r in planner.generate([fill(prompt, ex, c) for ex, c in zip(batch, cands)])]

            def check(j):
                return check_plan(plans[j], batch[j].hops, cands[j], kg, batch[j].topic_entity, encoder, tau)

            checks = [check(j) for j in range(len(batch))]
            retries = [0] * len(batch)
            for _ in range(cfg.get("max_retries", 2)):
                bad = [j for j, (_, problems) in enumerate(checks) if problems]
                if not bad:
                    break
                replies = planner.generate([fill(reprompt, batch[j], cands[j], plans[j], checks[j][1]) for j in bad])
                for j, reply in zip(bad, replies):
                    plans[j] = parse_plan(reply) or plans[j]
                    checks[j] = check(j)
                    retries[j] += 1
            for ex, plan, (scores, problems), n in zip(batch, plans, checks, retries):
                f.write(json.dumps({
                    "id": ex.id, "subquestions": [s["question"] for s in plan], "relations": [s["relation"] for s in plan],
                    "scores": [round(s, 4) for s in scores], "retries": n, "valid": not problems, "problems": problems,
                }, ensure_ascii=False) + "\n")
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
