"""Core data types shared across backends, agent, and eval.

Everything is a plain dataclass so the repo has zero required dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, List


@dataclass
class Frame:
    """One observation from the simulator (a 'dashcam frame' + ego state).

    The fields prefixed `latent_` represent ground-truth state the simulator
    knows but a real perception stack would not directly observe. The mock
    world-model backend is given oracle access to them to emulate an accurate
    imagination; a reactive baseline agent must NOT use them.
    """
    id: int
    t: float                      # seconds since episode start
    ego_speed: float              # m/s
    ego_dist: float               # m to the potential conflict point
    image_path: Optional[str] = None

    # Latent / ground-truth hazard description (oracle for the mock backend).
    latent_hazard_kind: Optional[str] = None     # e.g. "pedestrian", "vehicle"
    latent_cf_name: Optional[str] = None          # matching counterfactual id
    latent_enter_t: Optional[float] = None        # when hazard occupies lane
    hazard_revealed: bool = False                 # visible to plain perception yet?


@dataclass
class CounterfactualSpec:
    """A 'what-if' the agent asks the world model to roll out."""
    name: str
    prompt: str


@dataclass
class Future:
    """A predicted rollout produced by the Imaginer for one counterfactual."""
    spec_name: str
    horizon_s: float
    predicted_conflict: bool          # does this future contain a conflict?
    predicted_ttc: float              # s; large if no conflict
    summary: str = ""
    # In a real backend this would also carry generated video / latents.
    frames_meta: List[dict] = field(default_factory=list)


@dataclass
class RiskScore:
    value: float          # 0..1
    ttc_s: float
    severity: str         # "none" | "low" | "medium" | "high"
    rationale: str = ""


@dataclass
class ScoredFuture:
    future: Future
    risk: RiskScore


@dataclass
class Action:
    kind: str             # "maintain" | "slow" | "brake"
    reason: str = ""

    @property
    def decel(self) -> float:
        """Deceleration (m/s^2) this action commands, relative to brake_a."""
        return {"maintain": 0.0, "slow": 0.5, "brake": 1.0}[self.kind]


@dataclass
class StepResult:
    frame: Frame
    scored_futures: List[ScoredFuture]
    action: Action
    worst_risk: float
    chosen_cf: Optional[str]


@dataclass
class EpisodeResult:
    scenario: str
    agent: str
    steps: List[StepResult]
    collision: bool
    ttc_violation_steps: int
    min_ttc: float

    @property
    def n_steps(self) -> int:
        return len(self.steps)
