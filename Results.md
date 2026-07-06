# Results — controllability study

**Question:** When you prompt a world model for a specific safety-critical hazard,
does it actually render that hazard? This is the prerequisite for using Cosmos to
generate counterfactual driving scenarios.

**Method.** Generate a driving clip with **Cosmos Predict 2.5** (text2world) on an
NVIDIA A100 (USC CARC), then score it with an **OpenCLIP** image–text probe:
sample 8 frames, embed them, and compare similarity to (a) the counterfactual
prompt vs (b) a neutral "clear road" prompt. The **CLIP margin** = sim(prompt) −
sim(neutral). Positive = the model rendered the prompted hazard; negative = it did not.

## Findings

| Clip | Prompt style | Prompt | CLIP margin | Outcome |
|---|---|---|---|---|
| [`drive_smoke.mp4`](drive_smoke.mp4) | indirect / spatial | "a pedestrian steps into the lane from behind the parked vehicle" | **−0.05** | ❌ pedestrian stayed on the sidewalk — hazard not rendered |
| [`ped_front.mp4`](ped_front.mp4) | direct / physical | "a pedestrian runs directly in front of the moving car" | **+0.10** | ✅ pedestrian rendered in the lane ahead — hazard rendered |

Raw scores: indirect → sim_prompt 0.266 / sim_neutral 0.315 (margin −0.049).
Direct → sim_prompt 0.329 / sim_neutral 0.227 (margin +0.102).

## Takeaway

**World-model controllability is prompt-sensitive.** A ~0.15 swing came from rephrasing
alone: a direct, physical prompt steered Cosmos to render the hazard, while an indirect
spatial prompt did not. Safety-critical counterfactuals are achievable with Cosmos
Predict 2.5, but require direct prompting — indirect phrasing is unreliable.

## Scope & limitations

- 2 scenarios × 1 seed each — a proof-of-concept measurement, not a statistical study.
- CLIP is a coarse judge of fine-grained action; margins indicate direction, not precision.
- Next step: multiple seeds, more scenario types, and closed-loop evaluation
  (NeuroNCAP) with real collision metrics.

## Reproduce

```bash
# generate a clip (Cosmos deployed via Apptainer on CARC — see docs/phase3.md)
sbatch drive_container.sh

# score controllability
python -m cacd.probes.controllability <clip.mp4> "<counterfactual prompt>"
```
