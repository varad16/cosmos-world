"""Decision policy: turn scored futures into an action.

Core idea (the thesis): the agent plans against the WORST plausible imagined
future, not the average and not only what is currently visible.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from ..types import ScoredFuture, Action, Frame
from ..config import Config


def risk_to_action(risk: float, cfg: Config, reason: str = "") -> Action:
    if risk >= cfg.brake_threshold:
        return Action("brake", reason)
    if risk >= cfg.slow_threshold:
        return Action("slow", reason)
    return Action("maintain", reason or "No imminent hazard in predicted future.")


def select_action(scored: List[ScoredFuture], cfg: Config) -> Tuple[Action, float, Optional[str]]:
    """Pick the action by worst-case risk across all imagined futures."""
    if not scored:
        return Action("maintain", "No futures imagined."), 0.0, None
    worst = max(scored, key=lambda s: s.risk.value)
    action = risk_to_action(worst.risk.value, cfg, worst.risk.rationale)
    return action, worst.risk.value, worst.future.spec_name


def reactive_action(frame: Frame, cfg: Config) -> Action:
    """Baseline policy: react ONLY to a hazard once perception has revealed it.

    Uses no imagination and no latent state -> it commits late on occluded
    hazards. This is the comparison point the counterfactual agent beats.
    """
    if frame.hazard_revealed and frame.ego_speed > cfg.v_safe:
        ttc = frame.ego_dist / max(frame.ego_speed, 0.1)
        if ttc < 2.0:
            return Action("brake", "Reacting to revealed hazard.")
    return Action("maintain", "No hazard revealed yet.")
