"""Reasoning-trace logging.

Serializes each episode's full step-by-step trace (every imagined future, its
risk score and rationale, the chosen action, and the outcome) to a JSONL file at
traces/<scenario>.jsonl — one JSON object per simulation step. This is the raw
material for the "logged N reasoning traces" analysis and for inspecting agent
behavior after a run.

Pure standard library. One record per step keeps the format grep/jq-friendly.
"""
from __future__ import annotations

import json
import os
from typing import List

from .types import EpisodeResult, StepResult


def _step_record(scenario: str, agent: str, step: StepResult) -> dict:
    f = step.frame
    return {
        "scenario": scenario,
        "agent": agent,
        "t": f.t,
        "ego_speed": f.ego_speed,
        "ego_dist": f.ego_dist,
        "worst_risk": step.worst_risk,
        "chosen_counterfactual": step.chosen_cf,
        "action": step.action.kind,
        "action_reason": step.action.reason,
        "imagined_futures": [
            {
                "counterfactual": sf.future.spec_name,
                "risk": sf.risk.value,
                "ttc": sf.risk.ttc_s,
                "severity": sf.risk.severity,
                "rationale": sf.risk.rationale,
            }
            for sf in step.scored_futures
        ],
    }


def episode_records(ep: EpisodeResult) -> List[dict]:
    """Flatten an episode into one dict per step (final step carries outcome)."""
    records = [_step_record(ep.scenario, ep.agent, s) for s in ep.steps]
    if records:
        records[-1]["outcome"] = {
            "collision": ep.collision,
            "ttc_violation_steps": ep.ttc_violation_steps,
            "min_ttc": ep.min_ttc,
        }
    return records


def log_episode(ep: EpisodeResult, out_dir: str = "traces") -> str:
    """Append an episode's trace to traces/<scenario>.jsonl. Returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{ep.scenario}.jsonl")
    with open(path, "a") as f:
        for rec in episode_records(ep):
            f.write(json.dumps(rec) + "\n")
    return path


def count_traces(out_dir: str = "traces") -> int:
    """Total number of logged step-records across all trace files."""
    if not os.path.isdir(out_dir):
        return 0
    total = 0
    for name in os.listdir(out_dir):
        if name.endswith(".jsonl"):
            with open(os.path.join(out_dir, name)) as f:
                total += sum(1 for _ in f)
    return total
