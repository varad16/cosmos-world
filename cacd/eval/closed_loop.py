"""Phase 3 closed-loop runner with NeuroNCAP-style metrics.

Backend-agnostic: runs with the mock backend today (CPU) and with the real
Cosmos/NeuroNCAP backend once those adapters are wired. Reports a NeuroNCAP-style
score (0-5 proxy) and collision rate (fraction of scenarios with no collision).
"""
from __future__ import annotations

import json
from typing import List, Dict

from ..config import Config
from ..backends import build_backends, SCENARIOS
from ..agent import Tools, CounterfactualAgent, ReactiveBaselineAgent
from ..types import EpisodeResult


def neuroncap_style_score(ep: EpisodeResult, ttc_ref: float = 2.0) -> float:
    """0-5 proxy: 0 on collision, else 4 + how comfortably the hazard was cleared.

    This mirrors the *shape* of the real NeuroNCAP score (0 if collision, higher
    when the margin is larger). With the real backend, replace this with the
    score reported by NeuroNCAP's own evaluator (info['neuroncap_score']).
    """
    if ep.collision:
        return 0.0
    if ep.min_ttc >= 99.0:           # no hazard in this scenario
        return 5.0
    return round(4.0 + min(1.0, ep.min_ttc / ttc_ref), 2)


def _summary(results: List[EpisodeResult], agent: str) -> Dict:
    eps = [r for r in results if r.agent == agent]
    n = len(eps)
    collisions = sum(1 for r in eps if r.collision)
    scores = [neuroncap_style_score(r) for r in eps]
    return {
        "agent": agent,
        "episodes": n,
        "collision_rate": round(collisions / n, 3) if n else 0.0,
        "collision_avoidance_success_rate": round(1 - collisions / n, 3) if n else 0.0,
        "mean_neuroncap_style_score": round(sum(scores) / n, 2) if n else 0.0,
    }


def run_closed_loop(cfg: Config, scenarios: List[str] = None,
                    compare_baseline: bool = True) -> Dict:
    scenarios = scenarios or list(SCENARIOS.keys())
    imaginer, critic, simulator = build_backends(cfg)
    tools = Tools(imaginer, critic, simulator)

    cf_agent = CounterfactualAgent(tools, cfg)
    results: List[EpisodeResult] = []
    per_scenario = []
    base_agent = ReactiveBaselineAgent(tools, cfg) if compare_baseline else None

    for sc in scenarios:
        cf = cf_agent.run_episode(sc)
        results.append(cf)
        row = {"scenario": sc,
               "counterfactual": {"collision": cf.collision,
                                  "score": neuroncap_style_score(cf),
                                  "min_ttc": cf.min_ttc}}
        if base_agent:
            bl = base_agent.run_episode(sc)
            results.append(bl)
            row["reactive_baseline"] = {"collision": bl.collision,
                                        "score": neuroncap_style_score(bl),
                                        "min_ttc": bl.min_ttc}
        per_scenario.append(row)

    summary = {"counterfactual": _summary(results, "counterfactual")}
    if base_agent:
        summary["reactive_baseline"] = _summary(results, "reactive_baseline")

    return {"backend": cfg.backend, "scenarios": per_scenario, "summary": summary}


def write(report: Dict, path: str = "closed_loop_results.json") -> str:
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path
