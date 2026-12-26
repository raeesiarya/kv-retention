"""Compare all models and benchmarks of a run.

    kv-retention summary results/NAME

Reads the report of every benchmark and model, and writes to results/NAME/summary:

    summary.csv   every main estimate, one per line
    summary.md    the main results and the warnings
    parts.*       what brings the action to that of Full
    restore.*     the error of restoring a cache by causal prefill, by kind of step
    depth.*       the distance to Full as a function of the visible tool responses

And if `kv-retention latency` was run:

    latency.csv   the time to the first token of every timed step
    latency.*     that time against the length of the prompt
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

from kv_retention.measure.latency import CASES, cache_size
from kv_retention.trajectories.recording import read_recording

COLUMNS = {
    "self_full": "similarity of two draws of Full",
    "exact_self_full": "two draws of Full are equal",
    "distance_new": "distance of New",
    "part_text": "from the text",
    "part_cache": "from the cache",
    "part_responses": "from the responses",
    "nu_distance": "causal prefill against exact restore",
}
PART_LABELS = {
    "part_text": "own messages: text",
    "part_cache": "own messages: cache",
    "part_responses": "old tool responses",
}
# Whether the action uses a word that only an old tool response has
DETAIL_LABELS = {
    "only in old": "action uses a detail\nonly in old responses",
    "elsewhere": "all other steps",
}
# A validated order for color blindness. The markers tell the models apart without color.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
MARKERS = "osD^vPX*"
INK, SECONDARY, GRID = "#191919", "#666666", "#e4e4e4"


def load_reports(run: Path) -> list[dict]:
    """Read the reports of a run.

    Args:
        run: Directory of the run.

    Returns:
        The reports with their `benchmark` and `model`, in the order of the names.
    """
    found = []
    for path in sorted(run.glob("results/*/report.json")):
        config = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
        recording = read_recording(path.parent / config["run"])
        report = json.loads(path.read_text(encoding="utf-8"))
        found.append({"benchmark": recording.benchmark, "model": recording.label} | report)
    return found


def write_csv(reports: list[dict], path: Path) -> None:
    """Write every main estimate to a CSV file, one per line.

    Args:
        reports: The reports from `load_reports`.
        path: The file to write.
    """
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = "benchmark model steps trajectories quantity estimate lower upper"
        writer.writerow(columns.split())
        for report in reports:
            main = report["main"]
            row = [report["benchmark"], report["model"], main["steps"], main["trajectories"]]
            for quantity, value in main["estimates"].items():
                writer.writerow([*row, quantity, value["estimate"], *(value["interval"] or "  ")])


def _shown(value: dict | None) -> str:
    """Write an estimate for a table.

    Args:
        value: The estimate and its interval, or None if it was not measured.

    Returns:
        The estimate with its interval if there is one, or a dash without an estimate.
    """
    if not value or value["estimate"] is None:
        return "–"
    if value["interval"] is None:
        return f"{value['estimate']:.3f}"
    lower, upper = value["interval"]
    return f"{value['estimate']:.3f} [{lower:.3f}, {upper:.3f}]"


def make_markdown(reports: list[dict]) -> str:
    """Write the main results and the warnings as Markdown.

    Args:
        reports: The reports from `load_reports`.

    Returns:
        The text of summary.md.
    """
    header = ["benchmark", "model", "steps", *COLUMNS.values()]
    lines = [f"| {' | '.join(header)} |", f"|{' --- |' * len(header)}"]
    for report in reports:
        estimates = report["main"]["estimates"]
        cells = [report["benchmark"], report["model"], str(report["main"]["steps"])]
        cells += [_shown(estimates.get(name)) for name in COLUMNS]
        lines.append(f"| {' | '.join(cells)} |")
    lines += [
        "",
        "Causal prefill against exact restore, by whether the action uses a detail that is",
    ]
    lines += ["only in old tool responses:", "", "| benchmark | model | detail | steps | error |"]
    lines += ["| --- | --- | --- | --- | --- |"]
    for report in reports:
        for name, value in _restore_errors(report).items():
            steps = report["breakdowns"]["detail"][name]["steps"]
            cells = [report["benchmark"], report["model"], name, str(steps), _shown(value)]
            lines.append(f"| {' | '.join(cells)} |")
    lines += ["", "Intervals are 95 % intervals over trajectories."]
    warnings = [
        f"- {report['benchmark']}, {report['model']}: {warning}"
        for report in reports
        for warning in report["warnings"]
    ]
    if warnings:
        lines += ["", "Warnings:", "", *warnings]
    return "\n".join(lines) + "\n"


def load_latency(run: Path) -> list[dict]:
    """Read the timed restores of a run.

    Args:
        run: Directory of the run.

    Returns:
        For every benchmark and model that was timed: its `benchmark` and `model`, the
        `cache_bytes` of one token, and the `steps` in the order of their prompt lengths. A
        step has its `tokens` and, per case, the `prompt_tokens`, the median `seconds` and the
        largest number of `cached_tokens`.
    """
    found = []
    for path in sorted(run.glob("latency/*/config.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        recording = read_recording(path.parent / config["run"])
        steps = []
        for file in sorted(path.parent.glob("*/[0-9]*.json")):
            step = json.loads(file.read_text(encoding="utf-8"))
            for case in step["cases"].values():
                case["seconds"] = statistics.median(case["seconds"])
                case["cached_tokens"] = max(case["cached_tokens"])
            steps.append(step)
        steps.sort(key=lambda step: sum(step["tokens"].values()))
        entry = {"benchmark": recording.benchmark, "model": recording.label, "steps": steps}
        if steps:
            found.append(entry | {"cache_bytes": config["cache_bytes"]})
    return found


def write_latency_csv(timed: list[dict], path: Path) -> None:
    """Write the time to the first token of every timed step to a CSV file.

    Args:
        timed: The timed restores from `load_latency`.
        path: The file to write.
    """
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        columns = "benchmark model task step P S O N case prompt_tokens cached_tokens seconds"
        writer.writerow(columns.split())
        for entry in timed:
            for step in entry["steps"]:
                row = [entry["benchmark"], entry["model"], step["task"], step["step"]]
                row += [step["tokens"][source] for source in "PSON"]
                for name, case in step["cases"].items():
                    numbers = [case["prompt_tokens"], case["cached_tokens"], case["seconds"]]
                    writer.writerow([*row, name, *numbers])


def latency_markdown(timed: list[dict]) -> str:
    """Write what a restore after an eviction costs, and what the old tool responses hold.

    Args:
        timed: The timed restores from `load_latency`.

    Returns:
        The text for summary.md. Empty if nothing was timed.
    """
    if not timed:
        return ""
    header = ["benchmark", "model", "steps", "tokens read, exact", "tokens read, prefill"]
    header += ["first token, exact (s)", "first token, prefill (s)"]
    header += ["cache with old responses (GB)", "cache without (GB)"]
    lines = ["", "Restoring a cache after an eviction, medians over the timed steps:", ""]
    lines += [f"| {' | '.join(header)} |", f"|{' --- |' * len(header)}"]
    warm = []
    for entry in timed:
        steps, cache = entry["steps"], entry["cache_bytes"]
        cells = [entry["benchmark"], entry["model"], str(len(steps))]
        for field, shown in (("prompt_tokens", "{:.0f}"), ("seconds", "{:.2f}")):
            for case in CASES:
                median = statistics.median(step["cases"][case][field] for step in steps)
                cells.append(shown.format(median))
        for kept in ("PSON", "PSN"):
            sizes = [cache_size(sum(step["tokens"][s] for s in kept), cache) for step in steps]
            cells.append(f"{statistics.median(sizes) / 1e9:.2f}")
        lines.append(f"| {' | '.join(cells)} |")
        # A request that found a cache did not measure a restore.
        found = sum(
            case["cached_tokens"] > 0.01 * case["prompt_tokens"]
            for step in steps
            for case in step["cases"].values()
        )
        if found:
            warm.append(f"- {entry['benchmark']}, {entry['model']}: {found} timed requests")
    lines += ["", "Exact: the whole prompt is read, and the old tool responses are dropped again."]
    lines += ["Prefill: the prompt without them is read. One request at a time, on an empty cache."]
    if warm:
        lines += ["", "The cache was not empty, so these times are too short:", "", *warm]
    return "\n".join(lines) + "\n"


def plot_latency(timed: list[dict], models: list[str], out: Path) -> None:
    """Plot the time to the first token against the length of the prompt.

    Args:
        timed: The timed restores from `load_latency`.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.
    """
    figure, axes = _panels(timed, 3.6, 2.9)
    for entry in timed:
        axis, style = axes[entry["benchmark"]], _style(models, entry["model"])
        lengths = [sum(step["tokens"].values()) / 1000 for step in entry["steps"]]
        # The markers of the second case are hollow, since many points hide a dashed line.
        for case, look in zip(CASES, ({}, {"markerfacecolor": "white"}), strict=True):
            seconds = [step["cases"][case]["seconds"] for step in entry["steps"]]
            label = style | {"label": "_nolegend_" if look else style["label"]}
            axis.plot(lengths, seconds, linewidth=1.5, markersize=4, **label, **look)
    for axis in axes.values():
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_xlabel("tokens in the prompt (thousands)", color=SECONDARY)
        axis.set_ylim(bottom=0)
    label = "seconds to the first token\nfilled: exact restore, hollow: prefill"
    next(iter(axes.values())).set_ylabel(label, color=SECONDARY)
    _save(figure, axes, models, out)


def _panels(reports: list[dict], width: float, height: float):
    """Create a figure with one panel per benchmark.

    Args:
        reports: The reports from `load_reports`, or anything else with a `benchmark`.
        width: The width of one panel in inches.
        height: The height of the figure in inches.

    Returns:
        The figure, and its axes by benchmark.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot

    pyplot.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "text.color": INK})
    benchmarks = sorted({report["benchmark"] for report in reports})
    figure, axes = pyplot.subplots(
        1,
        len(benchmarks),
        figsize=(width * len(benchmarks), height),
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    for axis, benchmark in zip(axes[0], benchmarks, strict=True):
        axis.set_title(benchmark, loc="left", color=INK, fontsize=10)
        axis.tick_params(colors=SECONDARY, length=0)
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
    return figure, dict(zip(benchmarks, axes[0], strict=True))


def _save(figure, axes: dict, models: list[str], out: Path) -> None:
    """Add the legend, write a figure as PDF and PNG, and close it.

    Args:
        figure: The figure from `_panels`.
        axes: Its axes by benchmark.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.
    """
    from matplotlib import pyplot

    handles = {}
    for axis in axes.values():
        found = zip(*axis.get_legend_handles_labels(), strict=True)
        handles |= {label: handle for handle, label in found}
    shown = [model for model in models if model in handles]
    if len(models) > 1:
        figure.legend(
            [handles[model] for model in shown],
            shown,
            loc="outside upper left",
            ncols=2,
            frameon=False,
        )
    for suffix in ("pdf", "png"):
        figure.savefig(out.with_suffix(f".{suffix}"), dpi=200)
    pyplot.close(figure)


def _style(models: list[str], model: str) -> dict:
    """Choose the color and marker of a model.

    Args:
        models: All models, in the order of their colors.
        model: The model to draw.

    Returns:
        The arguments `color`, `marker` and `label` of a plot.
    """
    index = models.index(model)
    return {"color": COLORS[index], "marker": MARKERS[index], "label": model}


def _plot_rows(
    reports: list[dict], models: list[str], out: Path, rows: dict[str, str], values, axis_label: str
) -> None:
    """Plot an estimate and its interval for every row. It can be negative, so no bars.

    Args:
        reports: The reports from `load_reports`.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.
        rows: The labels of the rows, by key.
        values: Gives the estimates of a report under the keys of `rows`.
        axis_label: The label of the horizontal axis.
    """
    figure, axes = _panels(reports, 3.6, 0.9 + 0.55 * len(rows) + 0.2 * len(models))
    for report in reports:
        axis, model = axes[report["benchmark"]], report["model"]
        offset = (models.index(model) - (len(models) - 1) / 2) * 0.6 / max(len(models), 2)
        label = _style(models, model)
        for row, key in enumerate(rows):
            value = values(report).get(key)
            if not value or value["estimate"] is None:
                continue
            if value["interval"]:
                axis.plot(value["interval"], [row + offset] * 2, color=label["color"], linewidth=2)
            axis.plot(
                value["estimate"],
                row + offset,
                linestyle="none",
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=1,
                **label,
            )
    for axis in axes.values():
        axis.axvline(0, color=SECONDARY, linewidth=1)
        axis.grid(axis="x", color=GRID, linewidth=0.8)
        axis.set_yticks(range(len(rows)), list(rows.values()))
        axis.set_ylim(len(rows) - 0.5, -0.5)
        axis.set_xlabel(axis_label, color=SECONDARY)
    _save(figure, axes, models, out)


def plot_parts(reports: list[dict], models: list[str], out: Path) -> None:
    """Plot what brings the action to that of Full.

    Args:
        reports: The reports from `load_reports`.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.
    """

    def values(report: dict) -> dict:
        """Select the estimates that the rows show.

        Args:
            report: One of the reports.

        Returns:
            The main estimates by name.
        """
        return report["main"]["estimates"]

    _plot_rows(reports, models, out, PART_LABELS, values, "closer to Full")


def _restore_errors(report: dict) -> dict[str, dict]:
    """Return the error of a restore by causal prefill, for the two kinds of steps.

    Args:
        report: One of the reports.

    Returns:
        The estimate of `nu_distance` by kind of step. Empty if the report has no such breakdown.
    """
    groups = report["breakdowns"].get("detail", {})
    return {name: group["estimates"]["nu_distance"] for name, group in groups.items()}


def plot_restore(reports: list[dict], models: list[str], out: Path) -> None:
    """Plot the error of restoring a cache by causal prefill, by kind of step.

    Args:
        reports: The reports from `load_reports`.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.
    """
    label = "distance between Text and Kv"
    _plot_rows(reports, models, out, DETAIL_LABELS, _restore_errors, label)


def _depth_points(estimates: dict) -> dict[str, dict]:
    """Collect the distance to Full by the number of visible old tool responses.

    Args:
        estimates: The main estimates of a report.

    Returns:
        The estimates by number, in ascending order. 0 is Kv. Numbers without an estimate are left
        out.
    """
    points = {"0": estimates.get("distance_kv")}
    names = [name for name in estimates if name.startswith("distance_depth_")]
    for name in sorted(names, key=lambda name: int(name.rsplit("_", 1)[1])):
        points[name.rsplit("_", 1)[1]] = estimates[name]
    return {k: value for k, value in points.items() if value and value["estimate"] is not None}


def plot_depth(reports: list[dict], models: list[str], out: Path) -> bool:
    """Plot the distance to Full as a function of the visible tool responses.

    Args:
        reports: The reports from `load_reports`.
        models: All models, in the order of their colors.
        out: The files to write, without a suffix.

    Returns:
        Whether depth was measured, so that there is something to show.
    """
    curves = [(report, _depth_points(report["main"]["estimates"])) for report in reports]
    curves = [(report, points) for report, points in curves if len(points) > 1]
    if not curves:
        return False
    ticks = sorted({k for _, points in curves for k in points}, key=int)
    figure, axes = _panels([report for report, _ in curves], 3.6, 2.9)
    for report, points in curves:
        axis, style = axes[report["benchmark"]], _style(models, report["model"])
        x = [ticks.index(k) for k in points]
        values = list(points.values())
        axis.plot(
            x,
            [value["estimate"] for value in values],
            linewidth=2,
            markersize=6,
            markeredgecolor="white",
            markeredgewidth=1,
            **style,
        )
        if all(value["interval"] for value in values):
            lower, upper = zip(*(value["interval"] for value in values), strict=True)
            axis.fill_between(x, lower, upper, color=style["color"], alpha=0.12, linewidth=0)
    for axis in axes.values():
        axis.axhline(0, color=SECONDARY, linewidth=1)
        axis.grid(axis="y", color=GRID, linewidth=0.8)
        axis.set_xticks(range(len(ticks)), ticks)
        axis.set_xlabel("visible old tool responses", color=SECONDARY)
    next(iter(axes.values())).set_ylabel("distance to Full", color=SECONDARY)
    _save(figure, axes, models, out)
    return True


def main(arguments: list[str] | None = None) -> None:
    """Write the tables and figures of a run, and print the summary.

    Args:
        arguments: The options. Those of the process if None.

    Raises:
        SystemExit: If the run has no reports yet.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention summary", description="Compare all models and benchmarks of a run."
    )
    parser.add_argument("run", type=Path, help="results/NAME")
    args = parser.parse_args(arguments)
    reports = load_reports(args.run)
    if not reports:
        sys.exit(f"{args.run} has no reports yet, see kv-retention report")
    out = args.run / "summary"
    out.mkdir(exist_ok=True)
    write_csv(reports, out / "summary.csv")
    timed = load_latency(args.run)
    if timed:
        write_latency_csv(timed, out / "latency.csv")
    text = make_markdown(reports) + latency_markdown(timed)
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)
    models = sorted({report["model"] for report in reports})
    if len(models) > len(COLORS):
        print(f"No figures: they can tell {len(COLORS)} models apart, not {len(models)}.")
    else:
        plot_parts(reports, models, out / "parts")
        plot_restore(reports, models, out / "restore")
        plot_depth(reports, models, out / "depth")
        if timed:
            plot_latency(timed, models, out / "latency")
    print(f"Written to {out}")
