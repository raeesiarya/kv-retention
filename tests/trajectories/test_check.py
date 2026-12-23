from kv_retention.trajectories.check import problems
from tests.calls import make_call, save


def test_check_finds_missing_steps_and_failed_partitions(tmp_path):
    """Find all three problems of a trajectory without a task.

    Args:
        tmp_path: A directory for this test.
    """
    trajectory = save(
        tmp_path / "unmatched-0", make_call(0, 0), make_call(1, 2), make_call(2, 3, "partition: x")
    )
    assert len(problems(trajectory)) == 3
