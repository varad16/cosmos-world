"""Abstract backend interfaces.

Three seams the whole system is built around:

  Imaginer   -> the world model (Cosmos Predict 2.5). Rolls the current frame
                forward under a set of counterfactual prompts.
  Critic     -> the reasoning model (Cosmos Reason 2). Scores the risk of a
                predicted future.
  Simulator  -> the closed-loop environment (NeuroNCAP / Isaac Sim). Executes an
                action and returns the next frame.

Implement these three for any backend. The mock backend (mock.py) implements
all three on CPU; the cosmos/neuroncap stubs show where the real models attach.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Tuple

from ..types import Frame, CounterfactualSpec, Future, RiskScore, Action


class Imaginer(ABC):
    @abstractmethod
    def imagine(self, frame: Frame, specs: List[CounterfactualSpec]) -> List[Future]:
        ...


class Critic(ABC):
    @abstractmethod
    def score(self, future: Future, frame: Frame) -> RiskScore:
        ...


class Simulator(ABC):
    @abstractmethod
    def reset(self, scenario: str) -> Frame:
        ...

    @abstractmethod
    def step(self, action: Action) -> Tuple[Frame, bool, dict]:
        """Return (next_frame, done, info)."""
        ...
