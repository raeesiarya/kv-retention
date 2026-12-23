import json

import numpy as np

from kv_retention.benchmarks.browsecomp import read_evaluations
from kv_retention.benchmarks.swebench import read_report
from kv_retention.trajectories.check import problems
from kv_retention.trajectories.outcomes import attach
from kv_retention.trajectories.store import ModelCall, load_trajectory, save_call


def make_call(index, turns, error=None):
    size = 0 if error else turns + 3
    return ModelCall(
        index=index,
        started=10.0 * index,
        ended=10.0 * index + 4,
        request={"messages": [{"role": "user", "content": "blåbær"}]},
        response={"id": "x"},
        sampling={"temperature": 0.7},
        prompt_ids=np.arange(size, dtype=np.int32),
        output_ids=np.array([5, 6], dtype=np.int32),
        source=np.zeros(size, dtype=np.uint8),
        turn=np.minimum(np.arange(size, dtype=np.int32) - 1, turns - 1),
        harness=np.arange(size) % 2 == 1,
        error=error,
    )


def save(directory, *calls):
    for call in calls:
        save_call(directory, call)
    return load_trajectory(directory)


def test_round_trip(tmp_path):
    call = make_call(0, 2)
    loaded = save(tmp_path / "t", call).calls[0]
    for name, value in vars(call).items():
        if isinstance(value, np.ndarray):
            assert getattr(loaded, name).dtype == value.dtype
            np.testing.assert_array_equal(getattr(loaded, name), value)
        else:
            assert getattr(loaded, name) == value


def test_steps_leave_out_failed_and_discarded_calls(tmp_path):
    trajectory = save(
        tmp_path / "t",
        make_call(0, 0),
        make_call(1, 1),  # discarded, asked again
        make_call(2, 1, error="500"),
        make_call(3, 1),
        make_call(4, 2),
    )
    assert [c.index for c in trajectory.steps] == [0, 3, 4]
    # The tool call after step 0 ends when the first of the calls for step 1 starts.
    assert trajectory.tool_intervals() == [(4.0, 10.0), (34.0, 40.0)]
    assert problems(trajectory) == []


def test_steps_of_a_restarted_task_are_those_of_the_last_attempt(tmp_path):
    calls = [make_call(i, turns) for i, turns in enumerate([0, 1, 2, 0, 1, 2, 3])]
    assert [c.index for c in save(tmp_path / "t", *calls).steps] == [3, 4, 5, 6]


def test_check_finds_missing_steps_and_failed_partitions(tmp_path):
    trajectory = save(
        tmp_path / "unmatched-0", make_call(0, 0), make_call(1, 2), make_call(2, 3, "partition: x")
    )
    assert len(problems(trajectory)) == 3


def test_outcomes(tmp_path):
    evaluations = tmp_path / "evals"
    evaluations.mkdir()
    for query, completed, response, judge in [
        ("1", True, "a", {"correct": True}),
        ("2", True, "a", {"correct": None}),
        ("3", False, "", {"parse_error": True}),
    ]:
        result = {"query_id": query, "is_completed": completed, "response": response}
        path = evaluations / f"run_{query}_eval.json"
        path.write_text(json.dumps(result | {"judge_result": judge}))
    outcomes = read_evaluations(evaluations)
    assert {k: v["success"] for k, v in outcomes.items()} == {"1": True, "2": None, "3": False}

    run = tmp_path / "run"
    save(run / "1", make_call(0, 0))
    save(run / "9", make_call(0, 0))
    assert attach(run, outcomes) == ["9"]
    assert load_trajectory(run / "1").outcome == {"success": True, "status": "completed"}

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"resolved_ids": ["a"], "error_ids": ["b"], "submitted_ids": []}))
    assert read_report(report) == {
        "a": {"success": True, "status": "resolved"},
        "b": {"success": None, "status": "error"},
    }
