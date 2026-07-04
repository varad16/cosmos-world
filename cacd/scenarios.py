"""Scenario definitions and loader.

Scenarios can be loaded from a JSON file (examples/scenarios.json) so new
safety-critical cases can be added without touching code. If no file is found,
the built-in defaults below are used. This keeps the mock backend runnable with
zero configuration while making the scenario set extensible.
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

# Built-in defaults (used when no scenarios.json is present or a key is missing).
DEFAULT_SCENARIOS: Dict[str, dict] = {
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
    # New: a cyclist occluded by a parked vehicle, revealed very late (hard case).
    "occluded_cyclist": dict(
        v0=13.0, d0=28.0,
        hazard=dict(kind="cyclist", cf="cyclist_emerges", enter_t=2.4, reveal_t=2.1),
    ),
}


def _default_path() -> str:
    # repo_root/examples/scenarios.json  (this file lives at repo_root/cacd/scenarios.py)
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(os.path.dirname(here), "examples", "scenarios.json")


def load_scenarios(path: Optional[str] = None) -> Dict[str, dict]:
    """Return scenario configs, preferring a JSON file, falling back to defaults.

    JSON keys starting with '_' (e.g. '_comment') are ignored. Any scenario the
    JSON omits still falls back to its built-in default, so the file can be a
    partial override.
    """
    scenarios = {k: v for k, v in DEFAULT_SCENARIOS.items()}
    path = path or _default_path()
    if os.path.exists(path):
        try:
            with open(path) as f:
                data = json.load(f)
            for k, v in data.items():
                if k.startswith("_"):
                    continue
                if isinstance(v, dict):
                    scenarios[k] = v
        except (json.JSONDecodeError, OSError):
            pass  # malformed file -> keep defaults
    return scenarios
