"""Optional NeMo Agent Toolkit (NAT) integration.

This wraps the SAME three tools (imagine_future / score_risk / execute_action)
as a NeMo Agent Toolkit workflow, so the agentic loop can be driven by NAT
instead of the built-in orchestrator. It is guarded behind a soft import so the
repo runs without NAT installed.

The NeMo Agent Toolkit API surface evolves; treat the body below as a template
and adjust the registration calls to the installed version. Install with the
project's `nat` extra (see pyproject.toml) once you have access.
"""
from __future__ import annotations

from .tools import Tools
from ..config import Config


def nat_available() -> bool:
    try:
        import nat  # noqa: F401  (NeMo Agent Toolkit)
        return True
    except Exception:
        try:
            import aiq  # noqa: F401  (older import name)
            return True
        except Exception:
            return False


def build_nat_workflow(tools: Tools, cfg: Config):
    """Register the three tools as a NeMo Agent Toolkit workflow.

    Returns a callable workflow, or raises if NAT is not installed.
    """
    if not nat_available():
        raise RuntimeError(
            "NeMo Agent Toolkit not installed. `pip install .[nat]` and verify "
            "the registration API for your installed version."
        )

    # TEMPLATE — adjust to the installed NeMo Agent Toolkit API.
    #
    #   from nat.builder import WorkflowBuilder
    #   from nat.tool import tool
    #
    #   @tool(name="imagine_future")
    #   def _imagine(frame, specs): return tools.imagine_future(frame, specs)
    #
    #   @tool(name="score_risk")
    #   def _score(futures, frame): return tools.score_risk(futures, frame)
    #
    #   @tool(name="execute_action")
    #   def _execute(action): return tools.execute_action(action)
    #
    #   builder = WorkflowBuilder()
    #   builder.add_tools([_imagine, _score, _execute])
    #   return builder.build(system_prompt=_SYSTEM_PROMPT)
    raise NotImplementedError(
        "Fill in build_nat_workflow() against your installed NeMo Agent Toolkit."
    )


_SYSTEM_PROMPT = (
    "You are an autonomous-driving safety agent. Each step: call imagine_future "
    "to roll out counterfactual futures from the current frame, call score_risk "
    "on them, then choose maintain / slow / brake by planning against the "
    "highest-risk future. Call execute_action with your choice."
)
