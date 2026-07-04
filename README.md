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


## A note on tools / names

This repo uses **NeMo Agent Toolkit** and **FastMCP** for orchestration, the
**Cosmos** family (**Predict 2.5** + **Reason**) and **NeuroNCAP**/**NeuRAD** for
models and simulation, and **OpenCLIP** for the controllability probe.

## License

MIT — see [LICENSE](LICENSE).
