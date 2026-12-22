"""Tables of the measured states, and the verdict of the calibration checks.

    uv run python -m kv_retention.analysis.report data/results/RUN --known data/results/known.json

Writes report.json and report.csv to the directory of the results. Needs numpy only.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from kv_retention.measure.estimators import STATES, estimate
from kv_retention.trajectories.store import write_json

STEP_BINS = (0, 5, 10, 20, 40, 80)
LENGTH_BINS = (0, 4096, 8192, 16384, 32768, 65536)

# Limits of the calibration checks. The proposal asks for values close to zero and does not
# name them. They must be fixed before the main measurement and not after seeing it.
MAX_EPSILON = 0.05
MAX_ETA = 0.05
MIN_KNOWN = 0.9
MIN_SOLVED = 0.5


def load_steps(results: Path) -> list[dict]:
    """All results, with the outcome of the trajectory from the recorded run."""
    run = Path(json.loads((results / "config.json").read_text())["run"])
    outcomes: dict[str, str] = {}
    steps = []
    for path in sorted(results.glob("*/[0-9]*.json")):
        step = json.loads(path.read_text(encoding="utf-8"))
        task = step["task"]
        if task not in outcomes:
            file = run / task / "outcome.json"
            success = json.loads(file.read_text())["success"] if file.exists() else None
            outcomes[task] = {True: "solved", False: "failed", None: "unknown"}[success]
        steps.append(step | {"outcome": outcomes[task]})
    return steps


def _bin(value: int, edges: tuple[int, ...]) -> str:
    lower = max(edge for edge in edges if edge <= value)
    later = [edge for edge in edges if edge > lower]
    return f"{lower}-{later[0] - 1}" if later else f"{lower}+"


BREAKDOWNS = {
    "tool": lambda s: s["tool"],
    "answered_tool": lambda s: s["answered_tool"] or "none",
    "step": lambda s: _bin(s["step"], STEP_BINS),
    "context_length": lambda s: _bin(sum(s["tokens"].values()), LENGTH_BINS),
    "outcome": lambda s: s["outcome"],
    "harness_in_newest": lambda s: "yes" if s["harness_in_newest"] else "no",
}


def calibration(main: dict, known: dict | None) -> dict:
    """Whether every check holds. None means that there is not enough data to tell.

    The limits apply to the end of the interval, so a check does not pass on little data.
    """

    def bound(name: str, end: int) -> float | None:
        interval = main["estimates"].get(name, {}).get("interval")
        return None if interval is None else interval[end]

    epsilon, delta, eta = bound("epsilon", 1), bound("delta", 0), bound("eta", 1)
    checks = {
        "identity": None if epsilon is None else epsilon <= MAX_EPSILON,
        "random_control": None if delta is None else delta > 0,
        "nesting": None if eta is None else eta <= MAX_ETA,
        "known_states": None,
    }
    if known is not None:
        checks["known_states"] = all(
            result["solved"] >= MIN_SOLVED * result["draws"]
            and result["states"][design] >= MIN_KNOWN
            for design, result in known["designs"].items()
        )
    return checks


def make_report(steps: list[dict], known: dict | None = None, resamples: int = 10_000) -> dict:
    """The main results are over the steps with old tool responses. At the other steps
    Text, Kv and Full are the same computation, so they are reflex or written by
    construction."""
    main = [step for step in steps if step["tokens"]["O"] > 0]
    report = {
        "main": estimate(main, resamples),
        "all_steps": estimate(steps, resamples),
        "known_states": known,
        "breakdowns": {},
    }
    report["calibration"] = calibration(report["main"], known)
    report["usable"] = all(report["calibration"].values())
    for name, key in BREAKDOWNS.items():
        groups = defaultdict(list)
        for step in main:
            groups[key(step)].append(step)
        report["breakdowns"][name] = {
            group: estimate(members, resamples) for group, members in sorted(groups.items())
        }
    return report


def write_table(report: dict, path: Path) -> None:
    """All estimates, one per line."""
    sections = {("all", "main"): report["main"], ("all", "all_steps"): report["all_steps"]}
    for name, groups in report["breakdowns"].items():
        sections |= {(name, group): result for group, result in groups.items()}
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = "breakdown group steps trajectories quantity estimate lower upper"
        writer.writerow(columns.split())
        for (name, group), result in sections.items():
            for quantity, value in result["estimates"].items():
                size = [result["steps"], result["trajectories"]]
                interval = value["interval"] or ["", ""]
                writer.writerow([name, group, *size, quantity, value["estimate"], *interval])


def main() -> None:
    parser = argparse.ArgumentParser(description="Report the measured states.")
    parser.add_argument("results", type=Path)
    parser.add_argument("--known", type=Path, help="output of kv_retention.calibration.known")
    args = parser.parse_args()
    known = json.loads(args.known.read_text()) if args.known else None
    if known and known["model"] != json.loads((args.results / "config.json").read_text())["model"]:
        parser.error("the known states were measured with another model")
    report = make_report(load_steps(args.results), known)
    write_json(args.results / "report.json", report)
    write_table(report, args.results / "report.csv")

    result = report["main"]
    print(f"{result['steps']} steps with old tool responses, {result['trajectories']} trajectories")
    names = (*STATES, "gamma", "pi_old", "pi_old_without_harness", "malformed_full")
    for name in (*names, "epsilon", "delta", "eta", "position_change"):
        value = result["estimates"].get(name)
        if value and value["estimate"] is not None:
            low, high = value["interval"] or (float("nan"), float("nan"))
            print(f"{name:24} {value['estimate']:7.3f}  [{low:.3f}, {high:.3f}]")
    for name, holds in report["calibration"].items():
        verdict = {True: "holds", False: "FAILS", None: "not enough data"}[holds]
        print(f"calibration {name:16} {verdict}")
    if not report["usable"]:
        print("The calibration does not hold. Do not use the shares of the states.")


if __name__ == "__main__":
    main()
