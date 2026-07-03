from cacd.config import Config
from cacd.backends import build_backends, SCENARIOS
from cacd.agent import Tools, CounterfactualAgent, ReactiveBaselineAgent
from cacd.eval import run_all


def _tools(cfg):
    imaginer, critic, simulator = build_backends(cfg)
    return Tools(imaginer, critic, simulator)


def test_loop_runs_every_scenario():
    cfg = Config()
    agent = CounterfactualAgent(_tools(cfg), cfg)
    for sc in SCENARIOS:
        ep = agent.run_episode(sc)
        assert ep.n_steps > 0


def test_counterfactual_avoids_pedestrian_baseline_does_not():
    cfg = Config()
    cf = CounterfactualAgent(_tools(cfg), cfg).run_episode("pedestrian")
    bl = ReactiveBaselineAgent(_tools(cfg), cfg).run_episode("pedestrian")
    assert cf.collision is False
    assert bl.collision is True


def test_counterfactual_at_least_as_safe_overall():
    cfg = Config()
    report = run_all(cfg)
    s = report["summary"]
    cf = s["counterfactual"]["collision_avoidance_success_rate"]
    bl = s["reactive_baseline"]["collision_avoidance_success_rate"]
    assert cf >= bl
    assert s["counterfactual"]["ttc_violation_steps"] <= s["reactive_baseline"]["ttc_violation_steps"]


def test_nominal_is_safe_for_both():
    cfg = Config()
    cf = CounterfactualAgent(_tools(cfg), cfg).run_episode("nominal")
    bl = ReactiveBaselineAgent(_tools(cfg), cfg).run_episode("nominal")
    assert not cf.collision and not bl.collision
