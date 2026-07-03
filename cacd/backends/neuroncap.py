"""Real closed-loop simulator adapter: NeuroNCAP (Phase 3).

NeuroNCAP (Zenseact, open-source) runs an end-to-end AD planner in closed loop
against safety-critical scenarios built on nuScenes, rendered novel views with a
NeuRAD (NeRF) renderer. Scenario types: stationary / frontal / side. Metrics:
NeuroNCAP score (0-5) and collision rate (fraction of scenarios with no collision).
The base planners consume 360 camera input + can-bus + a high-level command and
output waypoints up to 3s. Ref: research.zenseact.com/publications/neuro-ncap/

Integration design (the research framing): our agent acts as a counterfactual
SAFETY LAYER on top of a base planner (UniAD/VAD). Each step:
  1. NeuroNCAP renders the current frame -> we expose it as Frame.image_path.
  2. The agent imagines counterfactuals (Cosmos) and scores risk (Reason).
  3. If worst-case risk is high, the agent OVERRIDES the base plan with a
     longitudinal command (maintain/slow/brake -> a braking trajectory);
     otherwise it passes the base plan through.
  4. NeuroNCAP executes the trajectory, renders the next frame, returns
     collision / score info.

This mirrors NeuroNCAP's own finding that trajectory post-processing sharply
reduces collisions — here the post-processor is an imagination-grounded agent.

Only the three methods below need wiring to the NeuroNCAP runner (marked WIRE).
"""
from __future__ import annotations

from typing import Tuple

from .base import Simulator
from ..types import Frame, Action
from ..realconfig import NeuroNCAPConfig


def action_to_target_speed(action: Action, current_speed: float, brake_a: float, dt: float) -> float:
    """Map a discrete action to a target longitudinal speed for the next step."""
    return max(0.0, current_speed - action.decel * brake_a * dt)


class NeuroNCAPSimulator(Simulator):
    def __init__(self, cfg: NeuroNCAPConfig):
        self.cfg = cfg
        self._runner = None
        self._init_runner()

    def _init_runner(self):
        # WIRE 1: construct the NeuroNCAP closed-loop runner with the base planner
        # (cfg.base_planner), the NeuRAD renderer checkpoint (cfg.renderer_ckpt),
        # and the scenario set (cfg.scenario_set). Import from the cloned repo at
        # cfg.repo_path. Left unconnected here so the rest of the system imports
        # cleanly without the NeuroNCAP environment installed.
        raise NotImplementedError(
            "Wire NeuroNCAPSimulator._init_runner() to the NeuroNCAP runner. "
            "See module docstring. Until then, use backend='mock'."
        )

    def reset(self, scenario: str) -> Frame:
        # WIRE 2: reset the runner to the next scenario instance, render frame 0,
        # save it to disk, and return a Frame with image_path set + ego state.
        raise NotImplementedError

    def step(self, action: Action) -> Tuple[Frame, bool, dict]:
        # WIRE 3: convert `action` to a longitudinal command / waypoints via
        # action_to_target_speed(), step the runner, render the next frame, and
        # return (frame, done, info) with info = {collision, neuroncap_score, min_ttc}.
        raise NotImplementedError
