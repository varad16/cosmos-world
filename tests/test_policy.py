from cacd.config import Config
from cacd.types import ScoredFuture, Future, RiskScore
from cacd.agent.policy import risk_to_action, select_action


def _sf(name, risk, ttc=1.0):
    return ScoredFuture(
        Future(name, 3.0, risk > 0.1, ttc),
        RiskScore(risk, ttc, "x", f"{name} risk {risk}"),
    )


def test_risk_thresholds():
    cfg = Config()
    assert risk_to_action(0.05, cfg).kind == "maintain"
    assert risk_to_action(0.30, cfg).kind == "slow"
    assert risk_to_action(0.70, cfg).kind == "brake"


def test_worst_case_selection():
    cfg = Config()
    scored = [_sf("nominal", 0.04), _sf("pedestrian_emerges", 0.71), _sf("cut_in", 0.33)]
    action, worst, chosen = select_action(scored, cfg)
    assert chosen == "pedestrian_emerges"
    assert worst == 0.71
    assert action.kind == "brake"


def test_empty_futures_safe_default():
    cfg = Config()
    action, worst, chosen = select_action([], cfg)
    assert action.kind == "maintain"
    assert chosen is None
