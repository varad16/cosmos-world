"""Command-line entrypoint.

Examples:
  python -m cacd.cli demo --scenario pedestrian
  python -m cacd.cli eval
  python -m cacd.cli eval --out results.json
"""
from __future__ import annotations

import argparse
import json

from .config import Config
from .backends import build_backends, SCENARIOS, COUNTERFACTUALS
from .agent import Tools, CounterfactualAgent
from .eval import run_all, write_results, run_closed_loop
from .eval.closed_loop import write as write_closed


def _fmt_action(kind: str) -> str:
    return {"maintain": "MAINTAIN", "slow": "SLOW", "brake": "BRAKE"}[kind]


def cmd_demo(args):
    cfg = Config.load(args.config)
    imaginer, critic, simulator = build_backends(cfg)
    tools = Tools(imaginer, critic, simulator)
    agent = CounterfactualAgent(tools, cfg)
    ep = agent.run_episode(args.scenario)

    print(f"\nScenario: {args.scenario}   agent: {agent.name}   backend: {cfg.backend}")
    print("-" * 72)
    for s in ep.steps:
        f = s.frame
        worst = max(s.scored_futures, key=lambda x: x.risk.value) if s.scored_futures else None
        wr = f"{s.worst_risk:0.2f}" if s.scored_futures else "  -"
        chosen = s.chosen_cf or "-"
        print(f"t={f.t:>4.1f}s  v={f.ego_speed:>5.1f}m/s  d={f.ego_dist:>6.1f}m  "
              f"worst_risk={wr}  via={chosen:<20}  -> {_fmt_action(s.action.kind)}")
        if worst and worst.risk.value >= cfg.slow_threshold:
            print(f"            reason: {worst.risk.rationale}")
    print("-" * 72)
    verdict = "COLLISION" if ep.collision else "avoided"
    print(f"result: {verdict}   ttc_violation_steps={ep.ttc_violation_steps}   min_ttc={ep.min_ttc}\n")


def cmd_eval(args):
    cfg = Config.load(args.config)
    report = run_all(cfg)
    s = report["summary"]
    print("\nPer-scenario (collision / ttc-violations / min-ttc):")
    print("-" * 72)
    for row in report["scenarios"]:
        cf, bl = row["counterfactual"], row["reactive_baseline"]
        print(f"{row['scenario']:<12}  cf: {str(cf['collision']):>5} {cf['ttc_violations']:>2} {cf['min_ttc']:>5}   "
              f"| baseline: {str(bl['collision']):>5} {bl['ttc_violations']:>2} {bl['min_ttc']:>5}")
    print("-" * 72)
    for name in ("counterfactual", "reactive_baseline"):
        m = s[name]
        print(f"{name:<18}  success={m['collision_avoidance_success_rate']:.2f}  "
              f"collisions={m['collisions']}/{m['episodes']}  "
              f"ttc_violations={m['ttc_violation_steps']}  mean_min_ttc={m['mean_min_ttc']}")
    if args.out:
        write_results(report, args.out)
        print(f"\nwrote {args.out}")
    print()


def cmd_closed_loop(args):
    cfg = Config.load(args.config)
    report = run_closed_loop(cfg)
    print(f"\nClosed-loop (backend: {report['backend']}) — NeuroNCAP-style score / collision")
    print("-" * 72)
    for row in report["scenarios"]:
        cf = row["counterfactual"]
        line = f"{row['scenario']:<12}  cf: score={cf['score']:<4} collision={str(cf['collision']):<5}"
        if "reactive_baseline" in row:
            bl = row["reactive_baseline"]
            line += f"   | baseline: score={bl['score']:<4} collision={str(bl['collision'])}"
        print(line)
    print("-" * 72)
    for name, m in report["summary"].items():
        print(f"{name:<18}  collision_rate={m['collision_rate']:.2f}  "
              f"mean_score={m['mean_neuroncap_style_score']}")
    if args.out:
        write_closed(report, args.out)
        print(f"\nwrote {args.out}")
    print()


def _add_config(sp):
    sp.add_argument("--config", default=None, help="optional JSON config path")


def main():
    p = argparse.ArgumentParser(prog="cacd", description="Counterfactual agentic driving evaluator")
    p.add_argument("--config", default=None, help="optional JSON config path")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("demo", help="run one episode and print the reasoning trace")
    d.add_argument("--scenario", default="pedestrian", choices=list(SCENARIOS.keys()))
    _add_config(d)
    d.set_defaults(func=cmd_demo)

    e = sub.add_parser("eval", help="run all scenarios for both agents")
    e.add_argument("--out", default=None, help="write results JSON here")
    _add_config(e)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("closed-loop", help="Phase 3 closed-loop run with NeuroNCAP-style metrics")
    c.add_argument("--out", default=None, help="write results JSON here")
    _add_config(c)
    c.set_defaults(func=cmd_closed_loop)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
