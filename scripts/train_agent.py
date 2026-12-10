"""Train the RL agent with REINFORCE. Checkpoints land in $KGQA_OUTPUT_DIR/agent/<dataset>/<method>/seed<k>/;
--resume continues from last.pt. --steps N stops after N optimizer steps (smoke tests).

Example: python scripts/train_agent.py --dataset pq-mix --seed 0
"""
import argparse

from kgqa.agent.trainer import train
from kgqa.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent/rl_only.yaml")
    ap.add_argument("--dataset", required=True, help="processed subset: pq-mix, pql-mix, metaqa-30k")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides seed in the config")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config, dataset=args.dataset)
    train(cfg, args.dataset, args.seed if args.seed is not None else cfg["seed"], args.steps, args.resume)
