"""Aggregate metrics over a set of episodes."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import List

from ..types import EpisodeResult


@dataclass
class Metrics:
    agent: str
    episodes: int
    collisions: int
    collision_avoidance_success_rate: float   # 1 - collisions/episodes
    ttc_violation_steps: int
    mean_min_ttc: float

    def as_dict(self):
        return asdict(self)


def aggregate(results: List[EpisodeResult], agent: str) -> Metrics:
    eps = [r for r in results if r.agent == agent]
    n = len(eps)
    collisions = sum(1 for r in eps if r.collision)
    ttc_v = sum(r.ttc_violation_steps for r in eps)
    finite_ttc = [r.min_ttc for r in eps if r.min_ttc < 99.0]
    mean_min_ttc = round(sum(finite_ttc) / len(finite_ttc), 2) if finite_ttc else float("nan")
    success = round(1.0 - collisions / n, 3) if n else 0.0
    return Metrics(agent, n, collisions, success, ttc_v, mean_min_ttc)
