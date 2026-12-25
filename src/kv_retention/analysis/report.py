"""Tables of the results, with the calibration next to them.

The results are distances between distributions of the action.

    kv-retention report results/NAME/results/RUN --known results/NAME/known-MODEL.json

Writes report.json and report.csv to the directory of the results. Needs numpy only.
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

from kv_retention.cache.conditions import ORDER
from kv_retention.measure.estimators import MEASURES, PARTS, estimate
from kv_retention.progress import bar
from kv_retention.trajectories.store import write_json

STEP_BINS = (0, 5, 10, 20, 40, 80)
LENGTH_BINS = (0, 4096, 8192, 16384, 32768, 65536)

# Beyond these the report prints a warning. They change no result. The size of a deviation
# matters relative to the effect it is compared with, so the deviations are always shown.
WARN_ERROR = 0.05
WARN_KNOWN = 0.9
WARN_SOLVED = 0.5
WARN_SELF = 0.1  # below this, actions share few words and their distance says little


DISTRIBUTIONS = [
    f"{prefix}{quantity}"
    for prefix in MEASURES
    for quantity in (
        "self_full",
        *(f"distance_{name}" for name in ORDER[:3]),
        *(f"overlap_{name}" for name in ORDER[:3]),
    )
]


def load_steps(results: Path) -> list[dict]:
    """Read all measured steps.

    Args:
        results: Directory of the results, with the file config.json.

    Returns:
        The steps, each with the `outcome` of its trajectory from the recorded run.
    """
    run = results / json.loads((results / "config.json").read_text())["run"]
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
    """Name the bin that a value is in.

    Args:
        value: The value.
        edges: The lower ends of the bins, in ascending order.

    Returns:
        The first and last value of the bin, or the first and a plus sign for the last bin.
    """
    lower = max(edge for edge in edges if edge <= value)
    later = [edge for edge in edges if edge > lower]
    return f"{lower}-{later[0] - 1}" if later else f"{lower}+"


BREAKDOWNS = {
    "tool": lambda s: s["tool"],
    "answered_tool": lambda s: s["answered_tool"] or "none",
    "step": lambda s: _bin(s["step"], STEP_BINS),
    "context_length": lambda s: _bin(sum(s["tokens"].values()), LENGTH_BINS),
    "outcome": lambda s: s["outcome"],
    "detail": lambda s: "only in old" if s["only_in_old"] else "elsewhere",
    "harness_in_newest": lambda s: "yes" if s["harness_in_newest"] else "no",
}


def warnings(main: dict, known: dict | None) -> list[str]:
    """Find what to look at before the results are used.

    Args:
        main: The estimates over the steps with old tool responses.
        known: The output of `kv-retention known`, or None if it was not run.

    Returns:
        One sentence per warning.
    """
    found = []
    values = main["estimates"]
    repeated = values.get("self_full")
    if repeated and repeated["estimate"] < WARN_SELF:
        found.append(
            f"two draws of Full share only {repeated['estimate']:.1%} of their words, so the "
            "distances are small for any condition: use the tool_ values (self_full)"
        )
    again = values.get("distance_full_again")
    if again and again["estimate"] > WARN_ERROR:
        found.append("Full differs from an ordinary request of Full (distance_full_again)")
    control = values.get("control_distance")
    if control and (control["interval"] is None or control["interval"][0] <= 0):
        found.append(
            "dropping random tokens is not clearly worse than dropping O_t (control_distance)"
        )
    malformed = values.get("malformed_full")
    if malformed and malformed["estimate"] > WARN_ERROR:
        found.append(f"{malformed['estimate']:.1%} of the actions of Full are malformed")
    if known is None:
        return [*found, "the known tasks were not measured"]
    return found + answer_warnings(known["answers"])


def answer_warnings(answers: dict) -> list[str]:
    """Find the known tasks that did not come out as designed.

    Args:
        answers: The `answers` in the output of `kv-retention known`.

    Returns:
        One sentence per warning.
    """
    found = []
    for design, result in answers.items():
        solved = result["right"]["full"]
        if solved < WARN_SOLVED:
            found.append(f"known {design}: Full is right in only {solved:.1%} of the draws")
            continue
        for condition, expected in result["expected"].items():
            share = result["right"][condition] / solved
            if (share < WARN_KNOWN) if expected else (share > 1 - WARN_KNOWN):
                found.append(
                    f"known {design}: {condition} is right in {result['right'][condition]:.1%} "
                    f"of the draws, and should {'' if expected else 'not '}be"
                )
    return found


def make_report(steps: list[dict], known: dict | None = None, resamples: int = 10_000) -> dict:
    """Estimate everything, over all steps and by group.

    The main results are over the steps with old tool responses. At the other steps Text, Kv and
    Full are the same computation, so nothing can depend on them.

    Args:
        steps: The steps from `load_steps`.
        known: The output of `kv-retention known`, or None if it was not run.
        resamples: The number of bootstrap resamples.

    Returns:
        The estimates `main`, `all_steps` and `breakdowns`, with `known` and the `warnings`.
    """
    main = [step for step in steps if step["tokens"]["O"] > 0]
    report = {
        "main": estimate(main, resamples),
        "all_steps": estimate(steps, resamples),
        "known": known,
        "breakdowns": {},
    }
    report["warnings"] = warnings(report["main"], known)
    for name, key in bar(BREAKDOWNS.items(), desc="intervals", unit="table", leave=False):
        groups = defaultdict(list)
        for step in main:
            groups[key(step)].append(step)
        report["breakdowns"][name] = {
            group: estimate(members, resamples) for group, members in sorted(groups.items())
        }
    return report


def write_table(report: dict, path: Path) -> None:
    """Write all estimates to a CSV file, one per line.

    Args:
        report: The report from `make_report`.
        path: The file to write.
    """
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


def main(arguments: list[str] | None = None) -> None:
    """Write the report of one benchmark and model, and print the main results.

    Args:
        arguments: The options. Those of the process if None.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention report", description="Report the results of one benchmark and model."
    )
    parser.add_argument("results", type=Path)
    parser.add_argument("--known", type=Path, help="output of kv-retention known")
    args = parser.parse_args(arguments)
    known = json.loads(args.known.read_text()) if args.known else None
    if known and known["model"] != json.loads((args.results / "config.json").read_text())["model"]:
        parser.error("the known tasks were measured with another model")
    report = make_report(load_steps(args.results), known)
    write_json(args.results / "report.json", report)
    write_table(report, args.results / "report.csv")

    result = report["main"]
    print(f"{result['steps']} steps with old tool responses, {result['trajectories']} trajectories")
    print("The interval is over trajectories.")
    distances = ("distance_depth_", "distance_rolling_", "loss_distance_", "restored_")
    sections = {
        "What brings the action to that of Full (sums to distance_new)": PARTS,
        "The same for exact actions": [f"exact_{name}" for name in PARTS],
        "The same for the tool": [f"tool_{name}" for name in PARTS],
        "Distribution of the action against Full": DISTRIBUTIONS,
        "Restoring by causal prefill": [f"{prefix}nu_distance" for prefix in MEASURES],
        "Depth and rolling cache": [n for n in result["estimates"] if n.startswith(distances)],
        "Calibration": (
            "distance_full_again",
            "control_distance",
            "position_distance",
        ),
        "Memory": ("pi_old", "pi_old_without_harness"),
    }
    for title, names in sections.items():
        if not any(name in result["estimates"] for name in names):
            continue  # not measured
        print(f"\n{title}")
        for name in names:
            value = result["estimates"].get(name)
            if value and value["estimate"] is not None:
                interval = value["interval"]
                shown = "" if interval is None else f"[{interval[0]:.3f}, {interval[1]:.3f}]"
                print(f"  {name:26} {value['estimate']:9.3f}  {shown}")
    for design, answers in (known["answers"] if known else {}).items():
        shares = "  ".join(f"{c} {share:.0%}" for c, share in answers["right"].items())
        print(f"\nknown {design}, right answers: {shares}")
    for warning in report["warnings"]:
        print(f"\nWARNING: {warning}")
