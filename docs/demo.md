# Demo guide

Three ways to show this project, from fastest to most impressive.

## 1. Terminal trace (10 seconds, zero setup)

```bash
python -m cacd.cli demo --scenario pedestrian
```

Walk through the printed trace: at `t=0.0s` the agent already imagines the
pedestrian (it is still occluded behind the truck) and starts slowing; by
`t=0.5s` risk crosses 0.50 and it commits to braking; the episode ends with
`result: avoided`. Then show the contrast:

```bash
python -m cacd.cli eval
```

Point at the summary line: the counterfactual agent avoids every hazard with
zero TTC violations; the reactive baseline collides on the occluded ones.

## 2. Interactive visual (great for a portfolio page or a talk)

Open `docs/demo.html` in any browser. Select the **Pedestrian emerges**
scenario and drag the time slider (or press play). Narrate it:

> "This road is one dashcam frame. Everything on top is the future the world
> model imagines. Watch the risk cross 0.5 and the decision flip to brake —
> *before* the pedestrian is physically there. That pre-emptive decision
> against an imagined hazard is the whole idea."

To record a GIF for the README:
- macOS: Cmd+Shift+5 to screen-record the browser, then convert with
  `ffmpeg -i demo.mov -vf "fps=12,scale=720:-1" docs/demo.gif`
- Linux: `peek` or `ffmpeg -f x11grab ...`
Drop the GIF at `docs/demo.gif` and it shows on the README automatically.

## 3. Full closed-loop on real models (the headline result)

Implement the adapter stubs (`cacd/backends/cosmos.py`,
`cacd/backends/neuroncap.py`), set `backend: "cosmos"` in a config JSON, and run
`python -m cacd.cli eval --config config.cosmos.json`. Record the NeuroNCAP
viewport alongside the live reasoning trace. See the roadmap in the README.

## Suggested 60-second script

1. "Self-driving stacks usually react to what they see. I built an agent that
   reacts to what it *imagines*."  (show `demo.html`, pedestrian)
2. "Cosmos Predict rolls out several what-if futures; Cosmos Reason scores each
   for risk; the agent plans against the worst one."  (show `architecture.svg`)
3. "Here it brakes before the pedestrian appears."  (scrub the slider)
4. "Across the scenario suite, that beats a reactive baseline."  (`cacd.cli eval`)
5. "The orchestration and eval harness are real and run on CPU; swapping in the
   real Cosmos models is a contained adapter — here's where it plugs in."
   (show `cosmos.py`)
