"""Backend factory."""
from __future__ import annotations

from ..config import Config
from .base import Imaginer, Critic, Simulator
from .mock import MockImaginer, MockCritic, MockSimulator, COUNTERFACTUALS, SCENARIOS


def build_backends(cfg: Config):
    """Return (imaginer, critic, simulator) for the configured backend."""
    if cfg.backend == "mock":
        return MockImaginer(), MockCritic(), MockSimulator(cfg)
    if cfg.backend == "cosmos":
        from ..realconfig import RealConfig
        from .cosmos import CosmosImaginer, CosmosReasonCritic
        from .neuroncap import NeuroNCAPSimulator
        rc = RealConfig.from_dict(cfg.real)
        return (CosmosImaginer(rc.predict),
                CosmosReasonCritic(rc.reason),
                NeuroNCAPSimulator(rc.neuroncap))
    raise ValueError(f"Unknown backend: {cfg.backend!r}")


__all__ = [
    "Imaginer", "Critic", "Simulator",
    "MockImaginer", "MockCritic", "MockSimulator",
    "COUNTERFACTUALS", "SCENARIOS", "build_backends",
]
