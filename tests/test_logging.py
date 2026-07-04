import json
import os
import tempfile

from cacd.config import Config
from cacd.backends import build_backends
from cacd.agent import Tools, CounterfactualAgent
from cacd.logging import episode_records, log_episode, count_traces


def _episode(scenario="pedestrian"):
    cfg = Config()
    imaginer, critic, simulator = build_backends(cfg)
    agent = CounterfactualAgent(Tools(imaginer, critic, simulator), cfg)
    return agent.run_episode(scenario)


def test_episode_records_shape():
    recs = episode_records(_episode("pedestrian"))
    assert len(recs) > 0
    r0 = recs[0]
    for key in ("scenario", "t", "action", "worst_risk", "imagined_futures"):
        assert key in r0
    assert len(r0["imagined_futures"]) >= 4          # the counterfactual library
    assert "outcome" in recs[-1]                      # final step carries outcome


def test_log_episode_writes_jsonl_and_counts():
    with tempfile.TemporaryDirectory() as d:
        path = log_episode(_episode("pedestrian"), out_dir=d)
        assert path.endswith("pedestrian.jsonl")
        with open(path) as f:
            lines = [json.loads(l) for l in f]
        assert len(lines) > 0
        assert count_traces(d) == len(lines)

        # appending a second episode grows the count
        log_episode(_episode("pedestrian"), out_dir=d)
        assert count_traces(d) == 2 * len(lines)


def test_count_traces_empty_dir_is_zero():
    with tempfile.TemporaryDirectory() as d:
        assert count_traces(d) == 0
