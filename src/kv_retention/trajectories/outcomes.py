"""Attach the task outcome to recorded trajectories.

    python -m kv_retention.trajectories.outcomes browsecomp RUN EVALUATION_DIRECTORY
    python -m kv_retention.trajectories.outcomes swebench RUN REPORT.json

The first reads the files of scripts_evaluation/evaluate_run.py of BrowseComp-Plus, the
second the report of the SWE-bench harness.
"""

import argparse
import json
from pathlib import Path

from kv_retention.trajectories.store import trajectory_directories, write_json


def browsecomp_outcomes(directory: Path) -> dict[str, dict]:
    """`success` is None if the judge gave no verdict on a completed answer."""
    outcomes = {}
    for path in sorted(directory.rglob("*_eval.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        completed = result["is_completed"] and bool(result["response"])
        success = result["judge_result"].get("correct") if completed else False
        status = "completed" if completed else "incomplete"
        outcomes[str(result["query_id"])] = {"success": success, "status": status}
    return outcomes


def swebench_outcomes(report: Path) -> dict[str, dict]:
    """`success` is None if the harness failed to evaluate the patch."""
    data = json.loads(report.read_text(encoding="utf-8"))
    outcomes = {}
    for key, success in (
        ("unresolved_ids", False),
        ("empty_patch_ids", False),
        ("error_ids", None),
        ("resolved_ids", True),
    ):
        for task_id in data.get(key, []):
            outcomes[task_id] = {"success": success, "status": key.removesuffix("_ids")}
    return outcomes


READERS = {"browsecomp": browsecomp_outcomes, "swebench": swebench_outcomes}


def attach(run: Path, outcomes: dict[str, dict]) -> list[str]:
    """Write outcome.json to every trajectory. Return the tasks without an outcome."""
    missing = []
    for directory in trajectory_directories(run):
        if directory.name in outcomes:
            write_json(directory / "outcome.json", outcomes[directory.name])
        else:
            missing.append(directory.name)
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description="Attach task outcomes to a recorded run.")
    parser.add_argument("benchmark", choices=READERS)
    parser.add_argument("run", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    outcomes = READERS[args.benchmark](args.results)
    missing = attach(args.run, outcomes)
    print(f"{len(outcomes)} outcomes read, {len(missing)} trajectories without an outcome")
    for task_id in missing:
        print(f"  {task_id}")


if __name__ == "__main__":
    main()
