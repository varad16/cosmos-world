# Cosmos Counterfactual Driving

**An agentic, world-model-grounded evaluator for safety-critical autonomous driving.**
A world model *imagines* several counterfactual futures from the current dashcam
frame, a reasoning critic *scores* the risk of each, and an agent *plans against
the worst plausible future* — braking before a hazard is ever physically visible.

> **Status.** The agent loop, decision policy, evaluation harness, **closed-loop
> runner**, and **OpenCLIP controllability probe** are implemented and run
> end-to-end **on CPU with zero dependencies** via a mock world-model backend.
> The real NVIDIA model backends are **wired but require the real stack to run**:
> Cosmos Predict 2.5 (subprocess CLI), Cosmos Reason (NIM HTTP), and NeuroNCAP
> (three documented `WIRE` points). See [docs/phase3.md](docs/phase3.md). Numbers
> below come from the mock simulator and demonstrate the *harness*, not real
> model performance.

![architecture](docs/architecture.svg)

## The idea in one picture

Most driving stacks react to what perception currently sees. This one reacts to
what a world model *imagines* could happen next. Each step, the agent asks the
imaginer for a fixed library of counterfactuals, the critic scores them, and the
policy commits to an action driven by the highest-risk future.

![counterfactual](docs/counterfactual.svg)

An interactive version of this loop lives at **[`docs/demo.html`](docs/demo.html)**
(open in any browser).

## Quickstart

No install required — pure standard library.

```bash
git clone <your-repo-url> cosmos-counterfactual-driving
cd cosmos-counterfactual-driving

# one episode, printed reasoning trace
python -m cacd.cli demo --scenario pedestrian

# full scenario suite: counterfactual agent vs reactive baseline
python -m cacd.cli eval --out results.json

# Phase 3 closed-loop run with NeuroNCAP-style score (mock backend, CPU)
python -m cacd.cli closed-loop --out closed_loop_results.json

# log full reasoning traces to traces/<scenario>.jsonl
python -m cacd.cli eval --out results.json --log

# render the comparison chart (needs matplotlib, else writes an SVG fallback)
python scripts/plot_results.py --in results.json --out docs/results.png

# run the tests
pip install pytest
python -m pytest -q
```

![results](docs/results.png)

*Counterfactual agent vs reactive baseline across 5 safety-critical scenarios
(mock backend). Scenarios are defined in [`examples/scenarios.json`](examples/scenarios.json)
and loaded at runtime, so new cases can be added without code changes.*

### What `demo` shows

```
t= 0.0s  v= 12.0m/s  d=  26.0m  worst_risk=0.38  via=pedestrian_emerges  -> SLOW
t= 0.5s  v= 10.8m/s  d=  20.6m  worst_risk=0.50  via=pedestrian_emerges  -> BRAKE
...
result: avoided   ttc_violation_steps=0   min_ttc=1.92
```

The agent imagines the pedestrian at `t=0` (while it is still occluded) and
brakes early. The reactive baseline only sees it once revealed — too late.

### What `eval` shows (mock backend)

| agent | collision-avoidance success | collisions | TTC violations |
|---|---|---|---|
| counterfactual (this work) | 1.00 | 0 / 4 | 0 |
| reactive baseline | 0.25 | 3 / 4 | 10 |

*Illustrative harness output, not real-model results.*

## How it works

The system is built around three pluggable seams (`cacd/backends/base.py`):

| Seam | Role | Mock backend | Real backend (Phase 3, wired) |
|---|---|---|---|
| `Imaginer` | roll the frame forward under each counterfactual | oracle extrapolation | **Cosmos Predict 2.5** (`examples/inference.py`, image2world) |
| `Critic` | score risk / TTC / severity of a future | calibrated TTC map | **Cosmos Reason** (OpenAI-compatible NIM) |
| `Simulator` | execute an action, render the next frame | point-mass longitudinal model | **NeuroNCAP** + NeuRAD renderer + UniAD/VAD |

The agent ([`cacd/agent/orchestrator.py`](cacd/agent/orchestrator.py)) calls three
tools — `imagine_future`, `score_risk`, `execute_action`
([`cacd/agent/tools.py`](cacd/agent/tools.py)) — and the policy
([`cacd/agent/policy.py`](cacd/agent/policy.py)) selects an action by **worst-case
risk** across imagined futures. The identical tool surface can be driven three ways:

- the built-in orchestrator (default, no extra deps),
- a **NeMo Agent Toolkit** workflow ([`cacd/agent/nat_workflow.py`](cacd/agent/nat_workflow.py), optional),
- a **FastMCP** server ([`cacd/mcp_server.py`](cacd/mcp_server.py), optional).

## Phase 3: real models

See **[docs/phase3.md](docs/phase3.md)** for full setup. In short: clone the
Cosmos Predict 2.5 and NeuroNCAP repos, start a Cosmos Reason NIM, fill in the
config, and run:

```bash
python scripts/phase3_smoke.py --config config.cosmos.json   # readiness checklist
python -m cacd.cli --config config.cosmos.json closed-loop    # real closed loop
```

Only three things must be verified against your installed versions: the Predict
output-mp4 filename, the Reason multimodal payload, and the three NeuroNCAP
`WIRE` points. Everything else is implemented.

### Controllability probe (OpenCLIP)

The biggest research risk is whether Cosmos actually renders the counterfactual
you asked for. The probe measures it: it CLIP-compares a generated rollout
against its prompt vs a neutral driving prompt; a positive margin means the world
model followed the instruction.

```bash
pip install .[clip]
```
```python
from cacd.probes import controllability_score
print(controllability_score("outputs/cosmos/cf_0_pedestrian_emerges.mp4",
                            "a pedestrian steps into the lane from behind the parked vehicle"))
```
Run this **before** the full loop — it's the cheapest way to find out if the
project's core assumption holds.

## Project layout

```
cacd/
  types.py             dataclasses (Frame, Future, RiskScore, Action, ...)
  config.py            thresholds + sim params
  realconfig.py        typed config for the real (Cosmos/Reason/NeuroNCAP/CLIP) backends
  scenarios.py         scenario loader (examples/scenarios.json, with fallbacks)
  logging.py           reasoning-trace logger -> traces/<scenario>.jsonl
  backends/
    base.py            Imaginer / Critic / Simulator interfaces
    mock.py            CPU backend — runs the whole loop, no deps
    cosmos.py          Cosmos Predict 2.5 (subprocess) + Reason (NIM HTTP) adapters
    neuroncap.py       closed-loop simulator adapter (3 WIRE points)
  agent/
    tools.py           imagine_future / score_risk / execute_action
    policy.py          worst-case risk -> action; reactive baseline
    orchestrator.py    the closed loop (counterfactual + baseline agents)
    nat_workflow.py    optional NeMo Agent Toolkit integration
  probes/
    controllability.py OpenCLIP probe: did Cosmos render the requested counterfactual?
  eval/
    metrics.py         success rate, TTC violations, min-TTC
    runner.py          run all scenarios, write results.json
    closed_loop.py     Phase 3 runner + NeuroNCAP-style score
  cli.py               `python -m cacd.cli demo|eval|closed-loop`
  mcp_server.py        optional FastMCP server
config.cosmos.json     example real-backend config
docs/                  architecture + counterfactual SVGs, interactive demo, phase3 guide
scripts/
  run_demo.py          one-liner demo over all scenarios
  phase3_smoke.py      real-stack readiness checklist
  plot_results.py      render results.json -> docs/results.png (SVG fallback)
tests/                 20 tests (policy, backends, loop, phase 3, scenarios, logging)
```

## Where to run it

| Mode | Hardware | Notes |
|---|---|---|
| Mock backend (default) | any laptop, CPU | the full loop, tests, eval, demo |
| FastMCP / NAT loop | any laptop, CPU | same mock backend, exercised over MCP / NeMo Agent Toolkit |
| Real Cosmos backend | **NVIDIA A100 / H100** (e.g. Lambda Cloud, or an Orin for the deployed side) | Cosmos Predict 2.5 + Reason 2 are heavy; pull from the NGC catalog |
| Closed-loop NeuroNCAP | A100 / H100 + renderer | needs a base AD model + neural renderer; nuScenes-derived scenarios |

## Roadmap

1. **Phase 0 — prove the heavy pieces in isolation:** Cosmos Predict 2.5 inference
   on one nuScenes frame; Cosmos Reason returning a structured risk score;
   NeuroNCAP baseline running one scenario. Verify current NGC model identifiers.
2. **Phase 1 — minimal open-loop:** one frame → imagine one future → score → action.
3. **Phase 2 — agentic counterfactual core:** three tools through NeMo Agent
   Toolkit + FastMCP; log every reasoning trace. **✓ implemented (mock backend).**
4. **Phase 3 — close the loop on NeuroNCAP:** real collision-avoidance +
   NeuroNCAP score vs a UniAD/VAD baseline. **✓ wired** (`cosmos.py`,
   `neuroncap.py`, `closed_loop.py`); needs the real stack to run — see
   [docs/phase3.md](docs/phase3.md).
5. **Phase 4 — write-up + artifacts:** metrics tables, comparison plots, demo GIF.

Recommended de-risking order in [docs/phase3.md](docs/phase3.md): run the
**OpenCLIP controllability probe** first, then Reason scoring, then open-loop,
then the full closed loop. If NeuroNCAP setup blocks you, the project still
stands as an **open-loop** counterfactual evaluator over real nuScenes clips.

## A note on tools / names

This repo uses **NeMo Agent Toolkit** and **FastMCP** for orchestration, the
**Cosmos** family (**Predict 2.5** + **Reason**) and **NeuroNCAP**/**NeuRAD** for
models and simulation, and **OpenCLIP** for the controllability probe. If you were
asking about a specific framework under a different name (e.g. you said "open claw"
— interpreted here as **OpenCLIP**), open an issue and it can be wired into the
same backend-seam design.

## License

MIT — see [LICENSE](LICENSE).
