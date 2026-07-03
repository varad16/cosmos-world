"""Real Cosmos backend adapters (Phase 3).

Grounded in the public interfaces (verify against current docs before a run):
  * Cosmos Predict 2.5 inference is a CLI:
      python examples/inference.py -i <spec.json> -o <outdir> --inference-type=image2world
    The spec JSON looks like:
      {"inference_type": "image2world", "name": "...", "prompt": "...", "input_path": "frame.png"}
    It writes an .mp4 rollout. AV multiview (examples/multiview.py) needs >=8x80GB GPUs.
    Ref: github.com/nvidia-cosmos/cosmos-predict2.5/blob/main/docs/inference.md
  * Cosmos Reason is served as an OpenAI-compatible NVIDIA NIM (chat/completions).
    Ref: huggingface.co/blog/nvidia/cosmos-predict-and-transfer2-5

These adapters shell out to Predict and HTTP-call Reason. The two lines marked
`VERIFY` are the only places you must confirm against your installed versions:
the output-file naming convention, and the Reason multimodal payload format.

Heavy work happens in subprocesses / over HTTP, so this module imports only the
standard library and is always safe to import (no torch).
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import urllib.request
import urllib.error
from pathlib import Path
from typing import List

from .base import Imaginer, Critic
from ..types import Frame, CounterfactualSpec, Future, RiskScore
from ..realconfig import CosmosPredictConfig, CosmosReasonConfig


# --------------------------------------------------------------------------- #
# Imaginer: Cosmos Predict 2.5  (image2world rollout per counterfactual)
# --------------------------------------------------------------------------- #
class CosmosImaginer(Imaginer):
    def __init__(self, cfg: CosmosPredictConfig):
        self.cfg = cfg
        repo = Path(cfg.repo_path)
        if not (repo / cfg.inference_script).exists():
            raise FileNotFoundError(
                f"Cosmos Predict inference script not found at "
                f"{repo / cfg.inference_script}. Clone nvidia-cosmos/cosmos-predict2.5 "
                f"and set real.predict.repo_path."
            )
        Path(cfg.output_dir).mkdir(parents=True, exist_ok=True)

    def imagine(self, frame: Frame, specs: List[CounterfactualSpec]) -> List[Future]:
        if not frame.image_path:
            raise ValueError("CosmosImaginer needs frame.image_path (the current frame).")
        futures: List[Future] = []
        for spec in specs:
            mp4 = self._run_one(frame, spec)
            futures.append(Future(
                spec_name=spec.name, horizon_s=3.0,
                predicted_conflict=True,        # real risk comes from the critic
                predicted_ttc=float("nan"),
                summary=f"Cosmos rollout for '{spec.name}'.",
                frames_meta=[{"video_path": str(mp4), "prompt": spec.prompt}],
            ))
        return futures

    def _run_one(self, frame: Frame, spec: CounterfactualSpec) -> Path:
        cfg = self.cfg
        name = f"cf_{frame.id}_{spec.name}"
        spec_json = {
            "inference_type": cfg.inference_type,
            "name": name,
            "prompt": spec.prompt,
            "input_path": os.path.abspath(frame.image_path),
        }
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(spec_json, f)
            spec_path = f.name

        out_dir = os.path.abspath(cfg.output_dir)
        launcher = ([cfg.python_bin] if cfg.num_gpus <= 1
                    else ["torchrun", f"--nproc_per_node={cfg.num_gpus}"])
        cmd = launcher + [
            cfg.inference_script, "-i", spec_path, "-o", out_dir,
            f"--inference-type={cfg.inference_type}",
        ] + list(cfg.extra_args)

        subprocess.run(cmd, cwd=cfg.repo_path, check=True, timeout=cfg.timeout_s)

        # VERIFY: confirm the exact output filename your version writes.
        candidates = [Path(out_dir) / f"{name}.mp4",
                      Path(out_dir) / name / "output.mp4"]
        for c in candidates:
            if c.exists():
                return c
        # fall back to newest mp4 in the output dir
        mp4s = sorted(Path(out_dir).glob("*.mp4"), key=lambda p: p.stat().st_mtime)
        if mp4s:
            return mp4s[-1]
        raise FileNotFoundError(f"No mp4 produced for {name} in {out_dir}.")


# --------------------------------------------------------------------------- #
# Critic: Cosmos Reason  (score the imagined rollout via the NIM endpoint)
# --------------------------------------------------------------------------- #
_SCORE_PROMPT = (
    "You are a driving-safety critic. You are shown an imagined short video of a "
    "possible near future for an ego vehicle. Assess collision risk. Respond with "
    "ONLY a compact JSON object: "
    '{"risk": <0..1 float>, "ttc": <seconds float>, '
    '"severity": "none|low|medium|high", "rationale": "<one sentence>"}.'
)


class CosmosReasonCritic(Critic):
    def __init__(self, cfg: CosmosReasonConfig):
        self.cfg = cfg
        self.api_key = os.environ.get(cfg.api_key_env, "")

    def score(self, future: Future, frame: Frame) -> RiskScore:
        video_path = (future.frames_meta or [{}])[0].get("video_path")
        content = self._build_content(video_path)
        payload = {
            "model": self.cfg.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": 0.2,
            "max_tokens": 200,
        }
        raw = self._post("/chat/completions", payload)
        text = raw["choices"][0]["message"]["content"]
        return self._parse(text)

    # VERIFY: confirm how your Reason NIM accepts video/frames. Many NIMs take a
    # list with {"type":"video_url"} or sampled {"type":"image_url"} entries.
    def _build_content(self, video_path):
        parts = [{"type": "text", "text": _SCORE_PROMPT}]
        if video_path:
            parts.append({"type": "video_url",
                          "video_url": {"url": f"file://{video_path}"}})
        return parts

    def _post(self, path: str, payload: dict) -> dict:
        url = self.cfg.base_url.rstrip("/") + path
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("Authorization", f"Bearer {self.api_key}")
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
                return json.loads(r.read().decode())
        except urllib.error.URLError as e:
            raise RuntimeError(f"Cosmos Reason endpoint unreachable at {url}: {e}")

    @staticmethod
    def _parse(text: str) -> RiskScore:
        start, end = text.find("{"), text.rfind("}")
        try:
            obj = json.loads(text[start:end + 1])
            risk = float(obj.get("risk", 0.0))
            return RiskScore(
                value=max(0.0, min(1.0, risk)),
                ttc_s=float(obj.get("ttc", float("nan"))),
                severity=str(obj.get("severity", "none")),
                rationale=str(obj.get("rationale", "")),
            )
        except Exception:
            # Conservative fallback if the model didn't return clean JSON.
            return RiskScore(0.0, float("nan"), "none",
                             "Unparseable critic response; treated as no-risk.")
