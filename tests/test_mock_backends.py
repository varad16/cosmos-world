from cacd.config import Config
from cacd.backends.mock import MockImaginer, MockCritic, MockSimulator, COUNTERFACTUALS


def test_imaginer_flags_matching_counterfactual():
    sim = MockSimulator(Config())
    frame = sim.reset("pedestrian")
    futures = MockImaginer().imagine(frame, COUNTERFACTUALS)
    by_name = {f.spec_name: f for f in futures}
    assert by_name["pedestrian_emerges"].predicted_conflict is True
    assert by_name["nominal"].predicted_conflict is False
    assert by_name["lead_vehicle_brakes"].predicted_conflict is False


def test_critic_risk_rises_as_ttc_shrinks():
    crit = MockCritic()
    sim = MockSimulator(Config())
    frame = sim.reset("pedestrian")
    far = crit.score(type(frame) and _future(3.0), frame).value
    near = crit.score(_future(0.5), frame).value
    assert near > far


def _future(ttc):
    from cacd.types import Future
    return Future("pedestrian_emerges", 3.0, True, ttc)


def test_simulator_runs_to_done():
    cfg = Config()
    sim = MockSimulator(cfg)
    from cacd.types import Action
    sim.reset("nominal")
    done = False
    steps = 0
    while not done and steps < 100:
        _, done, info = sim.step(Action("maintain"))
        steps += 1
    assert done
    assert "collision" in info
