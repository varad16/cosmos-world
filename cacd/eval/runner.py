"""Run all scenarios for both agents and aggregate metrics."""
from __future__ import annotations

import json
from typing import List, Dict

from ..config import Config
from ..backends import build_backends, SCENARIOS
from ..agent import Tools, CounterfactualAgent, ReactiveBaselineAgent
from ..types import EpisodeResult
from .metrics import aggregate, Metrics


def run_all(cfg: Config, scenarios: List[str] = None) -> Dict:
    scenarios = scenarios or list(SCENARIOS.keys())
    imaginer, critic, simulator = build_backends(cfg)
    tools = Tools(imaginer, critic, simulator)

    cf_agent = CounterfactualAgent(tools, cfg)
    base_agent = ReactiveBaselineAgent(tools, cfg)

    results: List[EpisodeResult] = []
    per_scenario = []
    for sc in scenarios:
        cf = cf_agent.run_episode(sc)
        bl = base_agent.run_episode(sc)
        results.extend([cf, bl])
        per_scenario.append({
            "scenario": sc,
            "counterfactual": {"collision": cf.collision, "ttc_violations": cf.ttc_violation_steps, "min_ttc": cf.min_ttc},
            "reactive_baseline": {"collision": bl.collision, "ttc_violations": bl.ttc_violation_steps, "min_ttc": bl.min_ttc},
        })

    cf_m: Metrics = aggregate(results, "counterfactual")
    bl_m: Metrics = aggregate(results, "reactive_baseline")
    return {
        "config": json.loads(cfg.to_json()),
        "scenarios": per_scenario,
        "summary": {"counterfactual": cf_m.as_dict(), "reactive_baseline": bl_m.as_dict()},
    }


def write_results(report: Dict, path: str = "results.json"):
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    return path
