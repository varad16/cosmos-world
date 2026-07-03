from cacd.config import Config
from cacd.eval import run_closed_loop, neuroncap_style_score
from cacd.realconfig import RealConfig


def test_closed_loop_runs_on_mock():
    cfg = Config()  # mock backend
    report = run_closed_loop(cfg)
    assert report["backend"] == "mock"
    assert "counterfactual" in report["summary"]
    cf = report["summary"]["counterfactual"]
    bl = report["summary"]["reactive_baseline"]
    # counterfactual agent should not be worse than the reactive baseline
    assert cf["collision_rate"] <= bl["collision_rate"]
    assert cf["mean_neuroncap_style_score"] >= bl["mean_neuroncap_style_score"]


def test_neuroncap_style_score_bounds():
    from cacd.types import EpisodeResult
    collided = EpisodeResult("x", "a", [], collision=True, ttc_violation_steps=2, min_ttc=0.1)
    clean = EpisodeResult("x", "a", [], collision=False, ttc_violation_steps=0, min_ttc=99.0)
    assert neuroncap_style_score(collided) == 0.0
    assert neuroncap_style_score(clean) == 5.0


def test_realconfig_parses_defaults_and_overrides():
    rc = RealConfig.from_dict({"predict": {"model_size": "14B", "num_gpus": 8}})
    assert rc.predict.model_size == "14B"
    assert rc.predict.num_gpus == 8
    # untouched sub-configs still get defaults
    assert rc.reason.model == "nvidia/cosmos-reason"
    assert rc.clip.model == "ViT-B-32"
