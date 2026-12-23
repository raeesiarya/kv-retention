from kv_retention.trajectories.outcomes import attach
from kv_retention.trajectories.store import load_trajectory
from tests.calls import make_call, save


def test_outcomes(tmp_path):
    """Store the outcome of one task, and name the task without one.

    Args:
        tmp_path: A directory for this test.
    """
    outcomes = {"1": {"success": True, "status": "completed"}}
    run = tmp_path / "run"
    save(run / "1", make_call(0, 0))
    save(run / "9", make_call(0, 0))
    assert attach(run, outcomes) == ["9"]
    assert load_trajectory(run / "1").outcome == {"success": True, "status": "completed"}
