import numpy as np

from kv_retention.trajectories.check import problems
from tests.calls import make_call, save


def test_round_trip(tmp_path):
    """Read a call exactly as it was stored.

    Args:
        tmp_path: A directory for this test.
    """
    call = make_call(0, 2)
    loaded = save(tmp_path / "t", call).calls[0]
    for name, value in vars(call).items():
        if isinstance(value, np.ndarray):
            assert getattr(loaded, name).dtype == value.dtype
            np.testing.assert_array_equal(getattr(loaded, name), value)
        else:
            assert getattr(loaded, name) == value


def test_steps_leave_out_failed_and_discarded_calls(tmp_path):
    """Use the last call of every turn as its step.

    Args:
        tmp_path: A directory for this test.
    """
    trajectory = save(
        tmp_path / "t",
        make_call(0, 0),
        make_call(1, 1),  # discarded, asked again
        make_call(2, 1, error="500"),
        make_call(3, 1),
        make_call(4, 2),
    )
    assert [c.index for c in trajectory.steps] == [0, 3, 4]
    assert problems(trajectory) == []


def test_steps_of_a_restarted_task_are_those_of_the_last_attempt(tmp_path):
    """Ignore the calls from before an interruption.

    Args:
        tmp_path: A directory for this test.
    """
    calls = [make_call(i, turns) for i, turns in enumerate([0, 1, 2, 0, 1, 2, 3])]
    assert [c.index for c in save(tmp_path / "t", *calls).steps] == [3, 4, 5, 6]
