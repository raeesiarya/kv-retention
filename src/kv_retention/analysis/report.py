"""Tables of the states, depth and location, with the calibration next to them.

    uv run python -m kv_retention.analysis.report data/results/RUN --known data/results/known.json

Writes report.json and report.csv to the directory of the results. Needs numpy only.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from kv_retention.cache.conditions import ORDER
from kv_retention.measure.estimators import STATES, estimate
from kv_retention.trajectories.store import write_json

STEP_BINS = (0, 5, 10, 20, 40, 80)
LENGTH_BINS = (0, 4096, 8192, 16384, 32768, 65536)

# Beyond these the report prints a warning. They change no result. The size of a deviation
# matters relative to the effect it is compared with, so the deviations are always shown.
WARN_ERROR = 0.05
WARN_KNOWN = 0.9
WARN_SOLVED = 0.5


DISTRIBUTIONS = [
    f"{prefix}{quantity}"
    for prefix in ("", "tool_")
    for quantity in (
        "self_full",
        *(f"distance_{name}" for name in ORDER[:3]),
        *(f"overlap_{name}" for name in ORDER[:3]),
    )
]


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


def warnings(main: dict, known: dict | None) -> list[str]:
    """What to look at before the results are used."""
    found = []
    values = main["estimates"]
    for name, meaning in (
        ("epsilon", "Full disagrees with itself"),
        ("eta", "nesting is violated"),
    ):
        value = values.get(name)
        if value and value["estimate"] > WARN_ERROR:
            found.append(f"{meaning} in {value['estimate']:.1%} of the draws ({name})")
    delta = values.get("delta")
    if delta and (delta["interval"] is None or delta["interval"][0] <= 0):
        found.append("dropping random tokens is not clearly worse than dropping O_t (delta)")
    malformed = values.get("malformed_full")
    if malformed and malformed["estimate"] > WARN_ERROR:
        found.append(f"{malformed['estimate']:.1%} of the actions of Full are malformed")
    if known is None:
        return [*found, "the known states were not measured"]
    for design, result in known["designs"].items():
        if result["solved"] < WARN_SOLVED * result["draws"]:
            found.append(f"known {design}: only {result['solved']}/{result['draws']} draws solved")
        if result["solved"] and result["states"][design] < WARN_KNOWN:
            found.append(f"known {design}: only {result['states'][design]:.1%} classified as such")
    return found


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
    report["warnings"] = warnings(report["main"], known)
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
    print("The interval is over trajectories.")
    prefixes = ("E_depth_", "E_rolling_", "loss_", "gain_", "depth_first_", "depth_lasting_")
    sections = {
        "States, for the same action": STATES,
        "States, for the same tool": [f"tool_{name}" for name in STATES],
        "Distribution of the action against Full": DISTRIBUTIONS,
        "Restoring by causal prefill": ("nu", "nu_distance", "tool_nu", "tool_nu_distance"),
        "Deviations of the calibration": ("epsilon", "eta", "delta", "position_change"),
        "Memory": ("gamma", "pi_old", "pi_old_without_harness", "phi_first", "phi_lasting"),
        "Depth and location": [n for n in result["estimates"] if n.startswith(prefixes)],
    }
    for title, names in sections.items():
        print(f"\n{title}")
        for name in names:
            value = result["estimates"].get(name)
            if value and value["estimate"] is not None:
                interval = value["interval"]
                shown = "" if interval is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
                print(f"  {name:26} {value['estimate']:9.3f}  {shown}")
    for warning in report["warnings"]:
        print(f"\nWARNING: {warning}")


if __name__ == "__main__":
    main()
