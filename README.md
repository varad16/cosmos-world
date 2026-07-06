# Cosmos Counterfactual Driving

**An agentic evaluator that imagines safety-critical "what-if" futures for autonomous driving.**
A world model (NVIDIA **Cosmos Predict 2.5**) generates counterfactual futures from a driving
frame; a critic scores each for collision risk; an agent plans against the worst-case future —
braking *before* a hazard is ever visible. Includes a real deployment of Cosmos on GPU (USC CARC)
and a measured **controllability study** of whether the world model actually renders the
counterfactuals it's prompted for.

![architecture](docs/architecture.svg)

---

## Two parts

**1. Agentic harness (runs on CPU, zero dependencies).**
The full loop — imagine → score → plan-against-worst-case → act — with pluggable backends and a
mock world-model backend so everything runs and is tested on a laptop. Compares a counterfactual
agent against a reactive baseline across safety-critical scenarios.

**2. Real Cosmos deployment + controllability study (GPU).**
Cosmos Predict 2.5 deployed on an NVIDIA A100 (USC CARC, via Apptainer). Generates real driving
counterfactuals from text prompts, then measures how faithfully the model follows them using an
OpenCLIP image–text alignment probe.

![counterfactual](docs/counterfactual.svg)

---

## Key result: controllability depends on prompt directness

Cosmos generates photorealistic driving video, but **whether it renders the prompted hazard is
prompt-sensitive.** Measured via CLIP margin (video–prompt similarity minus video–"clear road"
similarity positive = the counterfactual was rendered):

| Scenario | Prompt style | CLIP margin | Outcome |
|---|---|---|---|
| Pedestrian behind parked truck | indirect / spatial | **−0.05** | weak — person stayed on the sidewalk |
| Pedestrian in front of car | direct / physical | **+0.10** | controllable — pedestrian rendered in the lane ahead |

A ~0.15 swing from rephrasing alone. **Finding:** hazard counterfactuals are achievable but require
direct, physical prompts, indirect spatial phrasing is not reliably followed.
*(Scope: 2 scenarios × 1 seed each — a proof-of-concept measurement, not a statistical study. CLIP
is a coarse judge of fine-grained action.)*

---

## Quickstart (harness, no GPU)

```bash
python -m cacd.cli demo --scenario pedestrian     # one episode, printed reasoning trace
python -m cacd.cli eval --out results.json        # counterfactual vs reactive baseline
python -m cacd.cli closed-loop                     # NeuroNCAP-style score
python -m pytest -q                                # 20 tests
python scripts/plot_results.py --in results.json --out docs/results.png
```

![results](docs/results.png)

*Mock-backend comparison across 5 scenarios (counterfactual vs reactive baseline). Illustrates the
harness, not real-model performance.*

## How it works

Three pluggable seams (`cacd/backends/base.py`):

| Seam | Role | Mock backend | Real backend |
|---|---|---|---|
| `Imaginer` | roll the frame forward under each counterfactual | oracle extrapolation | **Cosmos Predict 2.5** (CLI, image/text2world) |
| `Critic` | score risk / TTC of a future | calibrated TTC map | **Cosmos Reason** (NIM) *(adapter)* |
| `Simulator` | execute an action, render the next frame | point-mass model | **NeuroNCAP** *(adapter)* |

The agent (`cacd/agent/`) calls three tools — `imagine_future`, `score_risk`, `execute_action` —
and picks an action by **worst-case risk** across imagined futures. The same tool surface can be
driven by the built-in orchestrator, a NeMo Agent Toolkit workflow, or a FastMCP server.
The **OpenCLIP controllability probe** lives in `cacd/probes/`.

## Running Cosmos on GPU USC CARC

Cosmos Predict 2.5 ships Docker-based and requires GLIBC ≥ 2.29, which older HPC nodes lack. The
deployment builds an **Apptainer** image from `nvidia/cuda:12.8.1-cudnn-devel-ubuntu24.04`
(GLIBC 2.39) and runs the venv inside it. Generate + score:

```bash
# generate a counterfactual clip (text2world) as a Slurm job
sbatch drive_container.sh          # writes outputs/<name>/<name>.mp4

# score controllability of the generated clip
python -m cacd.probes.controllability <clip.mp4> "<counterfactual prompt>"
```

Full setup (Apptainer build, checkpoint caching, gcc/Triton fixes) is documented in
[`docs/phase3.md`](docs/phase3.md).

## Project layout

```
cacd/
  types.py, config.py, scenarios.py, logging.py
  backends/    base + mock (CPU) + cosmos / neuroncap adapters
  agent/       tools, worst-case-risk policy, orchestrator, NeMo Agent Toolkit
  probes/      OpenCLIP controllability probe
  eval/        metrics, scenario runner, closed-loop (NeuroNCAP-style)
  cli.py       demo | eval | closed-loop
docs/          architecture + counterfactual diagrams, results plot, GPU setup guide
scripts/       run_demo, plot_results, phase3_smoke
tests/         20 tests
```

## Status

- Harness, policy, eval, and controllability probe are implemented and tested on CPU.
- Cosmos Reason (critic) and NeuroNCAP (closed-loop sim) are wired as adapters, closing that loop on
  real models is the next step.

## License

MIT — see [LICENSE](LICENSE).
