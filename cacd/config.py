"""Lightweight config. Pure-stdlib: defaults in code, optional JSON override."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from typing import Optional, Dict, Any


@dataclass
class Config:
    # Simulation
    dt: float = 0.5                 # s per step
    horizon_s: float = 6.0          # episode length
    brake_a: float = 5.0            # m/s^2 full-brake deceleration
    v_safe: float = 2.0             # m/s; below this at conflict = yielded
    ttc_threshold: float = 1.5      # s; below this = TTC violation

    # Risk -> action thresholds (matches the interactive demo)
    brake_threshold: float = 0.50
    slow_threshold: float = 0.28

    # Backend selection
    backend: str = "mock"           # "mock" | "cosmos"

    # Raw config for the real (cosmos/neuroncap/reason/clip) backends.
    # Parsed by cacd.realconfig.RealConfig when backend == "cosmos".
    real: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def load(path: Optional[str] = None) -> "Config":
        cfg = Config()
        if path:
            with open(path) as f:
                data = json.load(f)
            for k, v in data.items():
                if hasattr(cfg, k):
                    setattr(cfg, k, v)
        return cfg

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)
