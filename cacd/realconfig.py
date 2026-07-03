"""Typed config for the real (Phase 3) backends.

Parsed from the `real` block of a JSON config (see config.cosmos.json).
Nothing here imports torch / heavy deps, so it is always safe to import.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Any, List


@dataclass
class CosmosPredictConfig:
    repo_path: str = "/opt/cosmos-predict2.5"   # cloned nvidia-cosmos/cosmos-predict2.5
    python_bin: str = "python"                   # interpreter inside the cosmos env
    inference_script: str = "examples/inference.py"
    inference_type: str = "image2world"          # image2world | video2world | text2world
    checkpoint_dir: str = ""                      # if the script needs an explicit path
    model_size: str = "2B"                        # 2B | 14B
    num_gpus: int = 1                             # AV multiview needs >= 8 (80GB each)
    output_dir: str = "outputs/cosmos"
    extra_args: List[str] = field(default_factory=list)
    timeout_s: int = 1800


@dataclass
class CosmosReasonConfig:
    # Cosmos Reason is served as an OpenAI-compatible NVIDIA NIM.
    base_url: str = "http://localhost:8000/v1"
    model: str = "nvidia/cosmos-reason"
    api_key_env: str = "NIM_API_KEY"             # name of the env var holding the key
    max_frames: int = 8                           # frames sampled from the rollout
    timeout_s: int = 120


@dataclass
class NeuroNCAPConfig:
    repo_path: str = "/opt/neuro-ncap"
    python_bin: str = "python"
    base_planner: str = "uniad"                  # uniad | vad — the planner we wrap
    renderer_ckpt: str = ""                       # NeuRAD checkpoint
    scenario_set: str = "frontal"                # stationary | frontal | side | all
    horizon_s: float = 6.0


@dataclass
class ClipProbeConfig:
    model: str = "ViT-B-32"
    pretrained: str = "laion2b_s34b_b79k"
    frames: int = 8                               # frames sampled per rollout
    pass_threshold: float = 0.22                  # min CLIP sim to count as "controllable"


@dataclass
class RealConfig:
    predict: CosmosPredictConfig = field(default_factory=CosmosPredictConfig)
    reason: CosmosReasonConfig = field(default_factory=CosmosReasonConfig)
    neuroncap: NeuroNCAPConfig = field(default_factory=NeuroNCAPConfig)
    clip: ClipProbeConfig = field(default_factory=ClipProbeConfig)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "RealConfig":
        def sub(cls, key):
            return cls(**(d.get(key, {}) or {}))
        return RealConfig(
            predict=sub(CosmosPredictConfig, "predict"),
            reason=sub(CosmosReasonConfig, "reason"),
            neuroncap=sub(NeuroNCAPConfig, "neuroncap"),
            clip=sub(ClipProbeConfig, "clip"),
        )
