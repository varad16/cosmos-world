"""Tool wrappers around the backends.

These three functions are the 'tools' the agent calls. They are deliberately
plain so they can be (a) called directly by the built-in orchestrator,
(b) registered as a NeMo Agent Toolkit workflow, or (c) exposed over MCP
(see cacd/mcp_server.py). Keeping the tool surface identical across all three
is the whole point of the FastMCP/NAT design.
"""
from __future__ import annotations

from typing import List

from ..backends.base import Imaginer, Critic, Simulator
from ..types import Frame, CounterfactualSpec, Future, ScoredFuture, Action


class Tools:
    def __init__(self, imaginer: Imaginer, critic: Critic, simulator: Simulator):
        self.imaginer = imaginer
        self.critic = critic
        self.simulator = simulator

    def imagine_future(self, frame: Frame, specs: List[CounterfactualSpec]) -> List[Future]:
        """Roll the current frame forward under each counterfactual prompt."""
        return self.imaginer.imagine(frame, specs)

    def score_risk(self, futures: List[Future], frame: Frame) -> List[ScoredFuture]:
        """Score each imagined future for collision risk."""
        return [ScoredFuture(f, self.critic.score(f, frame)) for f in futures]

    def execute_action(self, action: Action):
        """Apply the chosen action in the simulator; returns (frame, done, info)."""
        return self.simulator.step(action)
