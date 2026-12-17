"""Train the RL agent with REINFORCE. Checkpoints land in $KGQA_OUTPUT_DIR/agent/<dataset>/<method>/seed<k>/;
--resume continues from last.pt. --steps N stops after N optimizer steps (smoke tests).

Example: python scripts/train_agent.py --dataset pq-mix --seed 0
"""
import argparse

import yaml

from kgqa.agent.trainer import train
from kgqa.config import load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/agent/rl_only.yaml")
    ap.add_argument("--dataset", required=True, help="processed subset: pq-mix, pql-mix, metaqa-30k")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None, help="overrides seed in the config")
    ap.add_argument("--kge", type=int, choices=[0, 1], default=None,
                    help="1/0 overrides use_kge_init and use_soft_reward together (A/B of ConvE, plan 2.6)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value (after --kge)")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    over = {} if args.kge is None else {"use_kge_init": bool(args.kge), "use_soft_reward": bool(args.kge)}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = yaml.safe_load(v)  # e.g. --set soft_reward_scale=0.1
    cfg = load_config(args.config, dataset=args.dataset, **over)
    train(cfg, args.dataset, args.seed if args.seed is not None else cfg["seed"], args.steps, args.resume)
