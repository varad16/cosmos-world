"""Optional FastMCP server exposing the agent tools over MCP.

Run:  python -m cacd.mcp_server     (requires `pip install .[mcp]`)

This lets an external agent (or NeMo Agent Toolkit's MCP client) drive the loop
by calling imagine_future / score_risk / execute_action remotely. Guarded so
the rest of the repo runs without fastmcp installed.
"""
from __future__ import annotations

from .config import Config
from .backends import build_backends, COUNTERFACTUALS
from .agent import Tools


def build_server():
    try:
        from fastmcp import FastMCP
    except Exception as e:  # pragma: no cover
        raise RuntimeError("fastmcp not installed. `pip install .[mcp]`.") from e

    cfg = Config()
    imaginer, critic, simulator = build_backends(cfg)
    tools = Tools(imaginer, critic, simulator)
    mcp = FastMCP("cacd")

    @mcp.tool()
    def reset(scenario: str = "pedestrian") -> dict:
        """Reset the simulator to a scenario; returns the first frame."""
        f = simulator.reset(scenario)
        return f.__dict__

    @mcp.tool()
    def imagine_and_score(scenario_unused: str = "") -> list:
        """Imagine the counterfactual library for the current frame and score it."""
        frame = simulator._frame()  # current frame
        futures = tools.imagine_future(frame, COUNTERFACTUALS)
        scored = tools.score_risk(futures, frame)
        return [{"cf": s.future.spec_name, "risk": s.risk.value,
                 "ttc": s.risk.ttc_s, "rationale": s.risk.rationale} for s in scored]

    @mcp.tool()
    def execute(action_kind: str = "maintain") -> dict:
        """Apply an action ('maintain'|'slow'|'brake'); returns next frame + info."""
        from .types import Action
        frame, done, info = tools.execute_action(Action(action_kind))
        return {"frame": frame.__dict__, "done": done, "info": info}

    return mcp


if __name__ == "__main__":
    build_server().run()
