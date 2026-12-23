"""Show how long the parts of a run took, and what they cost.

    kv-retention times results/pilot --price 1.41
    kv-retention times results/pilot --price 1.41 --tasks 25

With `--tasks`, it also estimates the same run with another number of tasks.
"""

import argparse
import json
from pathlib import Path

from kv_retention.progress import duration

FILE = "times.jsonl"
# The parts that take longer with more tasks. The others are the start of a server, the known
# tasks and downloads.
PER_TASK = ("record-", "check-", "measure-", "evaluate-", "report-")


def add_time(logs: Path, name: str, started: float, ended: float, done: bool) -> None:
    """Store how long a part of a run took.

    Args:
        logs: Directory of the log files.
        name: The part, which is the name of its log file.
        started: Seconds since the epoch, as `ended`.
        ended: When it finished or failed.
        done: Whether it finished.
    """
    entry = {"name": name, "started": started, "ended": ended, "done": done}
    with (logs / FILE).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(entry) + "\n")


def load_times(run: Path) -> list[dict]:
    """Read the times of a run, over all of its starts.

    Args:
        run: Directory of the run.

    Returns:
        One entry per part and start, in their order. Empty if nothing has run.
    """
    path = run / "logs" / FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def total_times(times: list[dict]) -> dict[str, float]:
    """Add up the time of every part, also of the starts that failed.

    Args:
        times: The entries from `load_times`.

    Returns:
        The seconds by name, in the order of the first start.
    """
    found: dict[str, float] = {}
    for entry in times:
        seconds = entry["ended"] - entry["started"]
        found[entry["name"]] = found.get(entry["name"], 0) + seconds
    return found


def estimate_times(times: list[dict], factor: float) -> dict[str, float]:
    """Estimate the times of a run with another number of tasks and no failures.

    Args:
        times: The entries from `load_times`.
        factor: How many times as many tasks it has.

    Returns:
        The seconds by name. An interrupted part continues, so all its starts count. The other
        parts begin anew, so only their last successful start counts.
    """
    found = {}
    for name, seconds in total_times(times).items():
        if name.startswith(PER_TASK):
            found[name] = seconds * factor
        else:
            done = [e["ended"] - e["started"] for e in times if e["name"] == name and e["done"]]
            if done:
                found[name] = done[-1]
    return found


def make_table(parts: dict[str, float], price: float | None) -> str:
    """Write times as a table.

    Args:
        parts: The seconds by name.
        price: The price of the machine per hour, or None to leave the costs out.

    Returns:
        One line per part, and the sum.
    """
    rows = [*parts.items(), ("total", sum(parts.values()))]
    width = max(len(name) for name, _ in rows)
    lines = []
    for name, seconds in rows:
        cost = "" if price is None else f"  ${seconds / 3600 * price:7.2f}"
        lines.append(f"  {name:{width}}  {duration(seconds):>8}{cost}")
    return "\n".join(lines)


def main(arguments: list[str] | None = None) -> None:
    """Print the times of a run.

    Args:
        arguments: The options. Those of the process if None.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention times", description="Show how long the parts of a run took."
    )
    parser.add_argument("run", type=Path, help="results/NAME")
    parser.add_argument("--price", type=float, help="of the machine per hour, in dollars")
    parser.add_argument("--tasks", type=int, help="estimate the run with this number of tasks")
    args = parser.parse_args(arguments)
    times = load_times(args.run)
    if not times:
        parser.error(f"{args.run} has no times yet")
    print(f"Time of the parts of {args.run}, over all starts:\n")
    print(make_table(total_times(times), args.price))
    if args.tasks is None:
        return
    config = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    if args.tasks < 1 or not config["tasks"]:
        parser.error("--tasks needs a positive number, and a run with a number of tasks")
    print(f"\nEstimate for {args.tasks} tasks instead of {config['tasks']}:\n")
    print(make_table(estimate_times(times, args.tasks / config["tasks"]), args.price))
    print("\nThis is too high if the run had fewer tasks than --workers, and rough with few tasks.")
