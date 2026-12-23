"""Summarize a recorded run and report what is wrong with it.

    kv-retention check results/NAME/trajectories/RUN

Exits with status 1 if a trajectory cannot be used for the measurement.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from kv_retention.progress import bar
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import Trajectory, load_trajectory, trajectory_directories


def problems(trajectory: Trajectory) -> list[str]:
    """Find what is wrong with a trajectory.

    Args:
        trajectory: The recorded task.

    Returns:
        One phrase per problem. A trajectory without any can be measured.
    """
    found = []
    if trajectory.task_id.startswith("unmatched-"):
        found.append("belongs to no task")
    failed = [c for c in trajectory.calls if (c.error or "").startswith("partition:")]
    if failed:
        found.append(f"{len(failed)} calls without a partition, first: {failed[0].error}")
    steps = trajectory.steps
    if not steps:
        found.append("has no steps")
    elif len(steps) != int(steps[-1].turn.max()) + 2:
        found.append(f"{len(steps)} steps recorded, but the last context has more turns")
    return found


def main(arguments: list[str] | None = None) -> None:
    """Print the problems and the size of a recorded run.

    Args:
        arguments: The options. Those of the process if None.

    Raises:
        SystemExit: Always, with status 1 if there are problems or no trajectories.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention check", description="Check recorded trajectories."
    )
    parser.add_argument("run", type=Path)
    run = parser.parse_args(arguments).run
    bad = calls = steps = tokens = old_tool = old_harness = newest_harness = without_outcome = 0
    directories = trajectory_directories(run)
    seconds, speeds = [], []
    for directory in bar(directories, desc="checking", unit="task", leave=False):
        trajectory = load_trajectory(directory)
        found = problems(trajectory)
        bad += bool(found)
        for problem in found:
            print(f"{trajectory.task_id}: {problem}")
        calls += len(trajectory.calls)
        for call in trajectory.calls:
            if len(call.output_ids) and call.ended > call.started:
                seconds.append(call.ended - call.started)
                speeds.append(len(call.output_ids) / seconds[-1])
        steps += len(trajectory.steps)
        tokens += sum(len(s.source) for s in trajectory.steps)
        for step in trajectory.steps:
            old = step.source == Source.OLD_TOOL
            old_tool += int(old.sum())
            old_harness += int((old & step.harness).sum())
            newest_harness += bool(np.any(step.harness & (step.source == Source.NEW_TOOL)))
        without_outcome += trajectory.outcome is None
    print(
        f"{len(directories)} trajectories, {bad} with problems, {without_outcome} without outcome"
    )
    print(f"{calls} model calls, {steps} of them steps")
    if seconds:
        print(
            f"{np.median(seconds):.1f} s per model call and {np.median(speeds):.0f} output tokens "
            "per second in each, both medians"
        )
    if tokens:
        print(f"{old_tool / tokens:.1%} of the context tokens are old tool responses")
        print(f"{old_harness / tokens:.1%} are old error messages of the harness, part of these")
        print(f"{newest_harness / steps:.1%} of the steps react to an error message of the harness")
    sys.exit(1 if bad or not directories else 0)
