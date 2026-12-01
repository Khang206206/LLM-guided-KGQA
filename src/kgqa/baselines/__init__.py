"""Baselines for comparison.

- llm_only: Qwen answers directly (no KG) -> lower bound on what the LLM knows
- tog_lite: Think-on-Graph-style LLM beam search over the local KG (MetaQA/PQ fit in memory, no SPARQL)
- rl_vanilla: agent with use_planner_reward=False and use_legat=False (== MultiHopKG-style)
"""
