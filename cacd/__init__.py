"""Counterfactual Agentic Driving (CACD).

An agentic closed-loop driving evaluator: a world model imagines several
counterfactual futures from the current frame, a reasoning critic scores the
risk of each, and an agent plans against the worst-case future.

Backends are pluggable. The MOCK backend runs the full loop on CPU with no
heavy dependencies. The Cosmos / NeuroNCAP backends are adapter stubs that you
implement against the real NVIDIA stack (see cacd/backends/cosmos.py).
"""

__version__ = "0.1.0"
