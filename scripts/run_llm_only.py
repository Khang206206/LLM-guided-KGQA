"""LLM-only baseline + T4 smoke test.

Loads the LLM ONCE, answers a random sample of questions from several datasets, then writes per dataset
    $KGQA_OUTPUT_DIR/llm_only/<dataset>/predictions.jsonl
    $KGQA_OUTPUT_DIR/llm_only/<dataset>/stats.json   (timing, s/question, GPU memory)
and appends Hits@1 / F1 (overall + per hop) to $KGQA_OUTPUT_DIR/results.csv.

Example (Colab T4):
    python scripts/run_llm_only.py --backend auto --sample 500 \
        --datasets pq-mix pql-mix metaqa-1hop metaqa-2hop metaqa-3hop
"""
import argparse
import json
import random
import time

from kgqa.baselines.llm_only import build_prompts, to_predictions
from kgqa.config import load_config
from kgqa.data.qa import load_qa
from kgqa.metrics import evaluate
from kgqa.planner import build_planner, cli_overrides
from kgqa.results import log_result
from kgqa.utils.gpu import gpu_info, torch_peak_mib
from kgqa.utils.paths import DATA_DIR, OUTPUT_DIR, REPO_ROOT


def main(args) -> None:
    cfg = load_config(args.config, **cli_overrides(args))
    template = (REPO_ROOT / args.prompt).read_text(encoding="utf-8")

    print(f"Loading LLM with backend={cfg['backend']} ...")
    t0 = time.perf_counter()
    llm = build_planner(cfg)
    load_s = time.perf_counter() - t0
    backend, model_name = llm.backend, llm.model_name  # resolved (backend=auto may have fallen back to hf)
    method = f"llm-only/{model_name.split('/')[-1]}"
    print(f"loaded in {load_s:.0f}s | GPU: {gpu_info()}")

    for dataset in args.datasets:
        examples = load_qa(DATA_DIR / "processed" / dataset / f"{args.split}.jsonl")
        if args.sample and args.sample < len(examples):
            examples = random.Random(args.seed).sample(examples, args.sample)

        t0 = time.perf_counter()
        replies = llm.generate(build_prompts(examples, template))
        gen_s = time.perf_counter() - t0

        preds = to_predictions(examples, replies)
        out_dir = OUTPUT_DIR / "llm_only" / dataset
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

        metrics = evaluate({p["id"]: p for p in preds}, examples)
        stats = {
            "dataset": dataset, "split": args.split, "n": len(examples), "backend": backend, "model": model_name,
            "load_s": round(load_s, 1), "gen_s": round(gen_s, 1), "s_per_question": round(gen_s / len(examples), 4),
            "gpu": gpu_info(), "torch_peak_mib": torch_peak_mib(), "metrics": metrics,
        }
        (out_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        log_result(method, dataset, args.split, metrics, notes=f"sample={len(examples)} seed={args.seed} backend={backend}")
        print(f"[{dataset}] n={len(examples)} hits@1={metrics['hits@1']:.3f} f1={metrics['f1']:.3f} "
              f"| {stats['s_per_question']:.3f}s/q")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/planner/qwen2.5-7b-awq.yaml")
    ap.add_argument("--backend", choices=["auto", "vllm", "hf"], help="override the config's backend")
    ap.add_argument("--tp", type=int, help="vLLM tensor_parallel_size (2 on Kaggle T4 x2)")
    ap.add_argument("--prompt", default="prompts/llm_only.txt")
    ap.add_argument("--datasets", nargs="+", default=["pq-mix", "pql-mix", "metaqa-1hop", "metaqa-2hop", "metaqa-3hop"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--sample", type=int, default=500, help="random questions per dataset (0 = all)")
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
