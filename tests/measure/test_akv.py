"""The measurement with a stand-in for the server."""

import json

import numpy as np
import pytest

from kv_retention.actions.parse import normalize_answer
from kv_retention.analysis.report import load_steps, make_report
from kv_retention.measure.akv import measure_run
from kv_retention.serving.akv import ServerError
from kv_retention.trajectories.store import load_outputs, load_trajectory
from tests.fake_akv import SETTINGS, Tokenizer, finished, record


def test_measurement_of_a_run(fake, tmp_path):
    """Measure a run that fails once, continue it, and check the files and estimates.

    Args:
        fake: Creates a stand-in for AKV.
        tmp_path: A directory for this test.
    """
    run = record(tmp_path / "run")
    # Two actions in turn, which depend on whether everything is visible.
    server = fake("m", lambda ids, i: finished([len(ids), i % 2, 0], 0))
    arguments = (run, tmp_path / "out", server.client, Tokenizer(), "m", SETTINGS, normalize_answer)
    server.failures = 1
    with pytest.raises(ServerError, match="scripted"):
        measure_run(*arguments, draws=4, workers=1)
    before = len(load_steps(tmp_path / "out"))
    measure_run(*arguments, draws=4)
    steps = load_steps(tmp_path / "out")
    assert before < len(steps) == 6
    path = tmp_path / "out" / "a" / "0002.json"
    step, outputs = json.loads(path.read_text()), load_outputs(path)
    assert set(outputs) == set(step["conditions"])
    for name, drawn in outputs.items():
        assert [len(x) for x in drawn] == step["conditions"][name]["lengths"] == [3] * 4
        assert [x.tolist()[1:] for x in drawn] == [[i % 2, 0] for i in range(4)]
    logprobs = load_outputs(path, logprobs=True)
    assert all(x.tolist() == [0, -0.5, -1] for drawn in logprobs.values() for x in drawn)
    assert all(request["return_logprob"] for request in server.requests)
    prompt = len(load_trajectory(run / "a").steps[2].prompt_ids)
    assert outputs["full"][0][0] == prompt > outputs["kv"][0][0]
    # With one old response, showing 4 or 11 of them is Full. This is generated and stored once.
    assert step["outputs"]["depth_4"] == step["outputs"]["depth_11"] == "full"
    with np.load(path.with_suffix(".npz")) as arrays:
        assert "depth_4" not in arrays
    sent = len(server.requests)
    measure_run(*arguments, draws=4)
    assert len(server.requests) == sent  # finished steps are not measured again
    with pytest.raises(ValueError, match="draws"):
        measure_run(*arguments, draws=8)
    with pytest.raises(ValueError, match="recorded with"):
        measure_run(*arguments[:4], "other", SETTINGS, None)

    report = make_report(steps, resamples=100)
    values = {k: v["estimate"] for k, v in report["main"]["estimates"].items()}
    # The stand-in shows the same number of tokens under Text and Kv, and another in Full.
    assert values["distance_full_again"] == values["part_cache"] == values["nu_distance"] == 0
    assert values["distance_kv"] > 0.3
    parts = [values[name] for name in ("part_text", "part_cache", "part_responses")]
    assert sum(parts) == pytest.approx(values["distance_new"])
    assert values["distance_depth_4"] == 0  # there are no more than two old responses
    assert values["loss_distance_rolling_12"] == 0


def test_some_steps_of_every_task(fake, tmp_path):
    """Measure only steps with old tool responses if their number is limited.

    Args:
        fake: Creates a stand-in for AKV.
        tmp_path: A directory for this test.
    """
    run = record(tmp_path / "run")  # only the last of three steps has old tool responses
    server = fake("m", lambda ids, i: finished([len(ids), 0], 0))
    arguments = (run, tmp_path / "out", server.client, Tokenizer(), "m", SETTINGS, None)
    measure_run(*arguments, draws=2, steps_per_task=2)
    measured = {(step["task"], step["step"]) for step in load_steps(tmp_path / "out")}
    assert measured == {("a", 2), ("b", 2)}
    with pytest.raises(ValueError, match="steps_per_task"):
        measure_run(*arguments, draws=2, steps_per_task=1)
