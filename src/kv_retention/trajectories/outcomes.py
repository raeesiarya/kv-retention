"""Attach the outcomes of the tasks to recorded trajectories."""

from pathlib import Path

from kv_retention.trajectories.store import trajectory_directories, write_json


def attach(run: Path, outcomes: dict[str, dict]) -> list[str]:
    """Write outcome.json to every trajectory.

    Args:
        run: Directory of the trajectories.
        outcomes: `success` and `status` by task id, see `Benchmark.evaluate`.

    Returns:
        The tasks without an outcome.
    """
    missing = []
    for directory in trajectory_directories(run):
        if directory.name in outcomes:
            write_json(directory / "outcome.json", outcomes[directory.name])
        else:
            missing.append(directory.name)
    return missing
