"""Orchestrators: run the closed loop for one episode.

CounterfactualAgent  -> imagines N futures, scores them, plans against worst.
ReactiveBaselineAgent -> reacts only to revealed hazards (comparison point).

The built-in orchestrator calls the tools directly. An optional NeMo Agent
Toolkit workflow that wraps the same three tools lives in nat_workflow.py.
"""
from __future__ import annotations

from typing import List

from .tools import Tools
from .policy import select_action, reactive_action
from ..backends.mock import COUNTERFACTUALS
from ..config import Config
from ..types import StepResult, EpisodeResult, CounterfactualSpec, Action


class CounterfactualAgent:
    name = "counterfactual"

    def __init__(self, tools: Tools, cfg: Config,
                 specs: List[CounterfactualSpec] = None):
        self.tools = tools
        self.cfg = cfg
        self.specs = specs or COUNTERFACTUALS

    def run_episode(self, scenario: str) -> EpisodeResult:
        frame = self.tools.simulator.reset(scenario)
        steps: List[StepResult] = []
        info = {"collision": False, "ttc_violations": 0, "min_ttc": 99.0}
        done = False
        while not done:
            futures = self.tools.imagine_future(frame, self.specs)
            scored = self.tools.score_risk(futures, frame)
            action, worst, chosen = select_action(scored, self.cfg)
            steps.append(StepResult(frame, scored, action, worst, chosen))
            frame, done, info = self.tools.execute_action(action)
        return _episode(scenario, self.name, steps, info)


class ReactiveBaselineAgent:
    name = "reactive_baseline"

    def __init__(self, tools: Tools, cfg: Config):
        self.tools = tools
        self.cfg = cfg

    def run_episode(self, scenario: str) -> EpisodeResult:
        frame = self.tools.simulator.reset(scenario)
        steps: List[StepResult] = []
        info = {"collision": False, "ttc_violations": 0, "min_ttc": 99.0}
        done = False
        while not done:
            action = reactive_action(frame, self.cfg)
            steps.append(StepResult(frame, [], action, 0.0, None))
            frame, done, info = self.tools.execute_action(action)
        return _episode(scenario, self.name, steps, info)


def _episode(scenario, name, steps, info) -> EpisodeResult:
    return EpisodeResult(
        scenario=scenario, agent=name, steps=steps,
        collision=bool(info["collision"]),
        ttc_violation_steps=int(info["ttc_violations"]),
        min_ttc=float(info["min_ttc"]),
    )
