#!/usr/bin/env python3
"""Thin demo wrapper. Prints the reasoning trace for each scenario.

Usage:  python scripts/run_demo.py
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cacd.config import Config
from cacd.backends import build_backends, SCENARIOS
from cacd.agent import Tools, CounterfactualAgent


def main():
    cfg = Config()
    imaginer, critic, simulator = build_backends(cfg)
    agent = CounterfactualAgent(Tools(imaginer, critic, simulator), cfg)
    for sc in SCENARIOS:
        ep = agent.run_episode(sc)
        verdict = "COLLISION" if ep.collision else "avoided"
        print(f"{sc:<12} steps={ep.n_steps:>2}  ttc_viol={ep.ttc_violation_steps:>2}  "
              f"min_ttc={ep.min_ttc:>5}  -> {verdict}")


if __name__ == "__main__":
    main()
