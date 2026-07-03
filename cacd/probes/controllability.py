"""Counterfactual controllability probe (OpenCLIP).

The single biggest research risk in this project is *controllability*: when we
prompt Cosmos for "a pedestrian emerges from behind the truck", does the world
model actually render that, or something else? If the rollout doesn't match the
prompt, every downstream risk score is meaningless.

This probe measures it directly. It samples frames from a generated rollout and
computes CLIP image-text similarity against (a) the counterfactual prompt and
(b) a neutral "normal driving" prompt. A controllable rollout scores higher on
its own prompt than on the neutral one, by a margin above a threshold.

Requires the `clip` extra:  pip install .[clip]   (open_clip_torch, torch, av)
Guarded so the rest of the repo runs without these installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..realconfig import ClipProbeConfig


@dataclass
class ControllabilityResult:
    prompt: str
    sim_prompt: float          # CLIP sim to the counterfactual prompt
    sim_neutral: float         # CLIP sim to a neutral driving prompt
    margin: float              # sim_prompt - sim_neutral
    controllable: bool         # margin >= threshold


_NEUTRAL = "a normal driving scene with no hazards, the road ahead is clear"


def _have_deps() -> bool:
    try:
        import torch, open_clip  # noqa: F401
        return True
    except Exception:
        return False


def _sample_frames(video_path: str, n: int):
    """Return up to n PIL frames sampled evenly from the video."""
    from PIL import Image
    try:
        import av
        container = av.open(video_path)
        frames = [f.to_image() for f in container.decode(video=0)]
    except Exception:
        import cv2  # fallback
        cap = cv2.VideoCapture(video_path)
        frames = []
        ok, img = cap.read()
        while ok:
            frames.append(Image.fromarray(img[:, :, ::-1]))
            ok, img = cap.read()
        cap.release()
    if not frames:
        return []
    step = max(1, len(frames) // n)
    return frames[::step][:n]


def controllability_score(video_path: str, prompt: str,
                          cfg: ClipProbeConfig = None) -> ControllabilityResult:
    """Compute how well a generated rollout matches its counterfactual prompt."""
    cfg = cfg or ClipProbeConfig()
    if not _have_deps():
        raise RuntimeError(
            "Controllability probe needs the clip extra: pip install .[clip] "
            "(open_clip_torch, torch, av, pillow)."
        )
    import torch, open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        cfg.model, pretrained=cfg.pretrained)
    tokenizer = open_clip.get_tokenizer(cfg.model)
    model.eval()

    frames = _sample_frames(video_path, cfg.frames)
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}.")

    with torch.no_grad():
        imgs = torch.stack([preprocess(f) for f in frames])
        img_feats = model.encode_image(imgs)
        img_feats /= img_feats.norm(dim=-1, keepdim=True)
        img_feat = img_feats.mean(dim=0, keepdim=True)
        img_feat /= img_feat.norm(dim=-1, keepdim=True)

        texts = tokenizer([prompt, _NEUTRAL])
        txt_feats = model.encode_text(texts)
        txt_feats /= txt_feats.norm(dim=-1, keepdim=True)

        sims = (img_feat @ txt_feats.T).squeeze(0)
        sim_prompt, sim_neutral = float(sims[0]), float(sims[1])

    margin = round(sim_prompt - sim_neutral, 4)
    return ControllabilityResult(
        prompt=prompt,
        sim_prompt=round(sim_prompt, 4),
        sim_neutral=round(sim_neutral, 4),
        margin=margin,
        controllable=margin >= cfg.pass_threshold,
    )
