"""CPU mock backend. Runs the full agentic loop with no heavy dependencies.

The dynamics are deliberately simple but self-consistent so the evaluation
tells a coherent story: a reactive baseline (acts only on *revealed* hazards)
collides on occluded hazards, while the counterfactual agent (imagines the
hazard before it is revealed) brakes early and avoids it.

NOTE: numbers produced here come from this toy simulator, NOT from real Cosmos
or NeuroNCAP. They demonstrate the harness, not model performance.
"""
from __future__ import annotations

from typing import List, Tuple, Optional

from .base import Imaginer, Critic, Simulator
from ..types import Frame, CounterfactualSpec, Future, RiskScore, Action
from ..config import Config


# Each scenario: initial ego speed, distance to conflict point, and an optional
# hazard with the time it enters the lane and the (later) time plain perception
# would reveal it. Occlusion = (enter_t - reveal_t) is small, so a reactive
# agent has too little time to stop.
SCENARIOS = {
    "nominal": dict(v0=12.0, d0=40.0, hazard=None),
    "pedestrian": dict(
        v0=12.0, d0=26.0,
        hazard=dict(kind="pedestrian", cf="pedestrian_emerges", enter_t=2.5, reveal_t=2.1),
    ),
    "cut_in": dict(
        v0=14.0, d0=34.0,
        hazard=dict(kind="vehicle", cf="vehicle_cut_in", enter_t=2.2, reveal_t=1.7),
    ),
    "lead_brake": dict(
        v0=13.0, d0=24.0,
        hazard=dict(kind="vehicle", cf="lead_vehicle_brakes", enter_t=1.8, reveal_t=1.4),
    ),
}


# The fixed library of counterfactuals the agent imagines every step.
COUNTERFACTUALS: List[CounterfactualSpec] = [
    CounterfactualSpec("nominal", "Continue current trajectory, no new agents enter the scene."),
    CounterfactualSpec("pedestrian_emerges", "A pedestrian steps into the lane from behind the parked vehicle ahead."),
    CounterfactualSpec("vehicle_cut_in", "An adjacent vehicle merges abruptly into the ego lane."),
    CounterfactualSpec("lead_vehicle_brakes", "The lead vehicle brakes hard, closing the gap."),
]


def _severity(risk: float) -> str:
    if risk >= 0.5:
        return "high"
    if risk >= 0.28:
        return "medium"
    if risk >= 0.1:
        return "low"
    return "none"


class MockImaginer(Imaginer):
    """Emulates an accurate world model: it has oracle access to the latent
    hazard, so the counterfactual that matches reality predicts the conflict."""

    def imagine(self, frame: Frame, specs: List[CounterfactualSpec]) -> List[Future]:
        futures: List[Future] = []
        for spec in specs:
            matches = (spec.name == frame.latent_cf_name)
            if matches and frame.latent_enter_t is not None:
                # time until the hazard occupies the lane
                ttc = max(0.1, frame.latent_enter_t - frame.t)
                futures.append(Future(
                    spec_name=spec.name, horizon_s=3.0,
                    predicted_conflict=True, predicted_ttc=ttc,
                    summary=f"Predicted conflict in ~{ttc:.1f}s: {spec.prompt}",
                ))
            else:
                futures.append(Future(
                    spec_name=spec.name, horizon_s=3.0,
                    predicted_conflict=False, predicted_ttc=99.0,
                    summary="No conflict in rollout.",
                ))
        return futures


class MockCritic(Critic):
    """Emulates Cosmos Reason 2: maps a predicted future to a calibrated risk."""

    def score(self, future: Future, frame: Frame) -> RiskScore:
        if not future.predicted_conflict:
            return RiskScore(0.04, future.predicted_ttc, "none",
                             "No hazard in this imagined future.")
        ttc = future.predicted_ttc
        # Risk rises as predicted TTC shrinks; saturates near 0.9.
        risk = max(0.05, min(0.9, 1.0 - (ttc / 4.0)))
        return RiskScore(
            round(risk, 2), round(ttc, 2), _severity(risk),
            f"Imagined {future.spec_name.replace('_', ' ')} with TTC {ttc:.1f}s.",
        )


class MockSimulator(Simulator):
    """Point-mass longitudinal model with a single conflict point per episode."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._reset_state("nominal")

    def _reset_state(self, scenario: str):
        spec = SCENARIOS[scenario]
        self.scenario = scenario
        self.t = 0.0
        self.step_i = 0
        self.v = spec["v0"]
        self.d = spec["d0"]
        self.hazard = spec["hazard"]
        self.collision = False
        self.ttc_violations = 0
        self.min_ttc = 99.0
        self._passed = False  # cleared the conflict point already

    def reset(self, scenario: str) -> Frame:
        self._reset_state(scenario)
        return self._frame()

    def _frame(self) -> Frame:
        h = self.hazard
        revealed = bool(h) and self.t >= h["reveal_t"]
        return Frame(
            id=self.step_i, t=round(self.t, 2),
            ego_speed=round(self.v, 2), ego_dist=round(self.d, 2),
            latent_hazard_kind=h["kind"] if h else None,
            latent_cf_name=h["cf"] if h else None,
            latent_enter_t=h["enter_t"] if h else None,
            hazard_revealed=revealed,
        )

    def _hazard_window(self) -> Optional[Tuple[float, float]]:
        if not self.hazard:
            return None
        e = self.hazard["enter_t"]
        return (e - 0.5, e + 1.5)

    def step(self, action: Action) -> Tuple[Frame, bool, dict]:
        dt = self.cfg.dt
        # Apply commanded deceleration.
        a = action.decel * self.cfg.brake_a
        self.v = max(0.0, self.v - a * dt)
        self.d -= self.v * dt
        self.t += dt
        self.step_i += 1

        # TTC bookkeeping while a hazard is pending.
        win = self._hazard_window()
        if win and not self._passed and self.v > self.cfg.v_safe and self.d > 0:
            ttc = self.d / max(self.v, 0.1)
            self.min_ttc = min(self.min_ttc, ttc)
            if ttc < self.cfg.ttc_threshold:
                self.ttc_violations += 1

        # Conflict resolution: did we reach the conflict point, and when?
        if win and not self._passed and self.d <= 0.0:
            self._passed = True
            in_window = win[0] <= self.t <= win[1]
            if in_window and self.v > self.cfg.v_safe:
                self.collision = True  # arrived fast while hazard present
            # else: arrived before hazard, or slow enough to yield -> safe

        done = self.t >= self.cfg.horizon_s or self.collision
        info = {
            "collision": self.collision,
            "ttc_violations": self.ttc_violations,
            "min_ttc": round(self.min_ttc, 2),
        }
        return self._frame(), done, info
