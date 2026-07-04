import json
import os
import tempfile

from cacd.scenarios import load_scenarios, DEFAULT_SCENARIOS
from cacd.backends import SCENARIOS


def test_defaults_load():
    sc = load_scenarios("/nonexistent/path.json")
    assert "pedestrian" in sc and "nominal" in sc


def test_new_cyclist_scenario_present():
    assert "occluded_cyclist" in SCENARIOS
    hz = SCENARIOS["occluded_cyclist"]["hazard"]
    assert hz["cf"] == "cyclist_emerges"


def test_json_overrides_and_ignores_comments():
    data = {
        "_comment": "ignore me",
        "custom": {"v0": 9.0, "d0": 20.0,
                   "hazard": {"kind": "pedestrian", "cf": "pedestrian_emerges",
                              "enter_t": 2.0, "reveal_t": 1.8}},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(data, f)
        path = f.name
    sc = load_scenarios(path)
    assert "custom" in sc              # override added
    assert "_comment" not in sc         # comment ignored
    assert "pedestrian" in sc           # defaults still present
    os.unlink(path)


def test_malformed_json_falls_back_to_defaults():
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        f.write("{ not valid json ]")
        path = f.name
    sc = load_scenarios(path)
    assert sc == DEFAULT_SCENARIOS
    os.unlink(path)
