"""Attach the outcomes of the tasks to recorded trajectories."""

from pathlib import Path

from kv_retention.trajectories.store import trajectory_directories, write_json


def attach(run: Path, outcomes: dict[str, dict]) -> list[str]:
    """Write outcome.json to every trajectory. Return the tasks without an outcome."""
    missing = []
    for directory in trajectory_directories(run):
        if directory.name in outcomes:
            write_json(directory / "outcome.json", outcomes[directory.name])
        else:
            missing.append(directory.name)
    return missing
