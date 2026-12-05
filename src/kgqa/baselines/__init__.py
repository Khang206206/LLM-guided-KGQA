"""Baselines for comparison.

- llm_only: Qwen answers directly (no KG) -> lower bound on what the LLM knows
- rl_vanilla: agent with use_planner_reward=False and use_legat=False (== MultiHopKG-style)
"""
