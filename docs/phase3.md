# Phase 3 — closing the loop on real models

Phase 3 swaps the mock backend for the real NVIDIA stack: **Cosmos Predict 2.5**
imagines each counterfactual, **Cosmos Reason** scores risk, and **NeuroNCAP**
runs the closed loop on nuScenes-derived safety-critical scenarios. The agent,
policy, and eval harness are unchanged — only the three backend adapters get wired.

> Honest scope: this is an **offline imagination-based safety evaluator**, not a
> real-time planner. Cosmos Predict generates video in seconds–minutes per
> rollout, so report wall-clock per rollout, never Hz.

## Hardware

| Piece | Needs |
|---|---|
| Cosmos Predict 2.5 (2B, single-view image2world) | 1× A100/H100 (80GB) |
| Cosmos Predict 2.5 (AV multiview) | **8× 80GB GPUs** |
| Cosmos Reason (NIM) | 1× GPU, or a hosted NIM endpoint |
| NeuroNCAP + NeuRAD renderer | 1× A100/H100 + the base AD model (UniAD/VAD) |

Easiest path: a single A100/H100 on Lambda Cloud for 2B single-view + a Reason
NIM. Multiview AV is the higher-fidelity (and far heavier) option.

## Setup

1. **Cosmos Predict 2.5**
   ```bash
   git clone https://github.com/nvidia-cosmos/cosmos-predict2.5 /opt/cosmos-predict2.5
   # follow its Setup Guide; download 2B checkpoints; smoke-test the example:
   #   python examples/inference.py -i assets/base/robot_pouring.json \
   #     -o outputs/base --inference-type=video2world
   ```
   Set `real.predict.repo_path` in `config.cosmos.json`.

2. **Cosmos Reason (NIM)** — start the microservice (or use a hosted endpoint),
   then set `real.reason.base_url` and export your key:
   ```bash
   export NIM_API_KEY=...        # name matches real.reason.api_key_env
   ```

3. **NeuroNCAP**
   ```bash
   git clone https://github.com/wljungbergh/NeuroNCAP /opt/neuro-ncap   # verify URL
   # set up the NeuRAD renderer checkpoint + a base planner (UniAD or VAD)
   ```
   Then implement the three `WIRE` points in `cacd/backends/neuroncap.py`.

4. **OpenCLIP controllability probe** (optional but recommended first):
   ```bash
   pip install .[clip]
   ```

5. **Verify readiness**
   ```bash
   python scripts/phase3_smoke.py --config config.cosmos.json
   ```

## Recommended order (de-risk before you wire the full loop)

1. **Controllability probe first.** Generate a handful of rollouts by hand with
   Cosmos Predict, then:
   ```python
   from cacd.probes import controllability_score
   r = controllability_score("outputs/cosmos/cf_0_pedestrian_emerges.mp4",
                             "a pedestrian steps into the lane from behind the parked vehicle")
   print(r)   # margin >= threshold => the world model followed the prompt
   ```
   If counterfactuals aren't controllable, fix prompting/conditioning before
   investing in the closed loop. This single check most reduces project risk.

2. **Reason scoring next.** Confirm `CosmosReasonCritic` returns clean JSON risk
   on a known-dangerous vs known-safe clip. Verify the multimodal payload format
   for your NIM (the one `VERIFY` line in `cosmos.py`).

3. **Open-loop eval.** Run the imaginer+critic over real nuScenes frames without
   NeuroNCAP. Already valid and publishable as an open-loop counterfactual evaluator.

4. **Closed loop.** Wire NeuroNCAP, then:
   ```bash
   python -m cacd.cli --config config.cosmos.json closed-loop --out closed_loop_results.json
   ```

## What to verify against current docs (only three things)

- `cosmos.py` → the **output mp4 filename** convention of your Predict version.
- `cosmos.py` → the **Reason NIM multimodal payload** (video vs sampled frames).
- `neuroncap.py` → the **three WIRE points** (runner init, reset, step).

Everything else (agent loop, policy, metrics, CLI, probe) is implemented.

## Reporting results honestly

Replace the NeuroNCAP-style score proxy in `cacd/eval/closed_loop.py` with the
score NeuroNCAP's own evaluator returns (`info['neuroncap_score']`). Report
collision rate and NeuroNCAP score vs a UniAD/VAD baseline, plus per-rollout
wall-clock. Only then do the metrics on your résumé become real.
