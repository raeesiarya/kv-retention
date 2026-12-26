"""Run the whole experiment with one command.

This starts the servers, records the agents, measures in AKV, times the restore of a cache,
evaluates the tasks and writes the reports.

    kv-retention run --models gpt-oss-20b --tasks 5 --name pilot
    kv-retention run --models gpt-oss-20b --tasks 5 --name pilot --dry-run

Everything is written to results/NAME. The same command continues a run that was
interrupted. This file only calls the commands of the single steps, which also work alone.
"""

import argparse
import json
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

from kv_retention import doctor, paths, times
from kv_retention.analysis.report import WARN_KNOWN, WARN_SOLVED
from kv_retention.benchmarks import benchmarks
from kv_retention.benchmarks.base import Benchmark, Job
from kv_retention.calibration.known import WORKERS
from kv_retention.measure.steps import ANALYSES, positive
from kv_retention.models import ConfigError, ModelConfig, find_config
from kv_retention.processes import RunError, Runner, own_command
from kv_retention.progress import read_log
from kv_retention.serving.serve import CONTEXT_LENGTH, PORTS, VLLM_VERSION
from kv_retention.trajectories.outcomes import attach
from kv_retention.trajectories.store import start_results, write_json

STEPS = doctor.STEPS
# Results with other values of these are not mixed in one directory.
SETTINGS = (
    "tasks",
    "steps_per_task",
    "draws",
    "analyses",
    "seed",
    "max_tokens",
    "context_length",
)


def check_known(known: dict) -> list[str]:
    """Find what speaks against a measurement with this model and server.

    Smaller deviations are only warnings in the report. The result of `latent` is not known.

    Args:
        known: The output of `kv-retention known`.

    Returns:
        One sentence per problem.
    """
    found = []
    for design, result in known["answers"].items():
        if design == "latent":
            continue
        full, new = result["right"]["full"], result["right"]["new"]
        if full < WARN_SOLVED:
            found.append(f"{design}: Full is right in only {full:.1%} of the draws")
        elif not result["expected"]["new"] and new / full > 1 - WARN_KNOWN:
            found.append(f"{design}: New is right in {new:.1%} of the draws without the code")
    return found


class Experiment:
    """All steps of one model."""

    def __init__(
        self, args: argparse.Namespace, model: ModelConfig, runner: Runner, out: Path
    ) -> None:
        """Prepare the steps. Nothing runs yet.

        Args:
            args: The options of `kv-retention run`.
            model: The model to measure.
            runner: Runs the programs, or only prints them.
            out: Directory of the run.
        """
        self.args, self.model, self.runner, self.out = args, model, runner, out
        self.benchmarks = [benchmarks()[name] for name in args.benchmarks]
        self.known = out / f"known-{model.label}.json"

    def _done(self, step: str) -> Path:
        """Name the file that marks a step as done.

        Args:
            step: The step with its benchmark and model.

        Returns:
            The path of the file.
        """
        return self.out / "done" / step

    def _pending(self, step: str) -> list[Benchmark]:
        """Find the benchmarks for which a step still has to run.

        Args:
            step: A name from `STEPS`.

        Returns:
            The benchmarks. Empty if the step was not chosen.
        """
        if step not in self.args.steps:
            return []
        label = self.model.label
        return [b for b in self.benchmarks if not self._done(f"{step}-{b.name}-{label}").exists()]

    def _finish(self, step: str) -> None:
        """Mark a step as done, except in a dry run.

        Args:
            step: The step with its benchmark and model.
        """
        if not self.runner.dry:
            self._done(step).parent.mkdir(exist_ok=True)
            self._done(step).touch()

    def _job(self, benchmark: Benchmark) -> Job:
        """Describe the work for a benchmark, and create its directories.

        Args:
            benchmark: The benchmark to run.

        Returns:
            The benchmark with this model.
        """
        directory = f"{benchmark.name}-{self.model.label}"
        job = Job(
            model=self.model,
            runner=self.runner,
            tasks=self.args.tasks or None,
            workers=self.args.workers,
            model_url=f"http://localhost:{self.args.proxy_port}/v1",
            search_port=self.args.search_port,
            shared=self.out,
            agent=self.out / "agents" / directory,
            evaluation=self.out / "evaluation" / directory,
            downloads=self.args.data_dir,
        )
        if not self.runner.dry:
            job.agent.mkdir(parents=True, exist_ok=True)
            job.evaluation.mkdir(parents=True, exist_ok=True)
        return job

    def _server(self, system: str, port: int, ready: str, options: str):
        """Prepare a model server.

        Args:
            system: "vllm" or "akv".
            port: The port of the server.
            ready: The path that answers once the server is ready.
            options: More options for the server, as one text.

        Returns:
            A context manager in which the server runs.
        """
        arguments = [system, self.model.argument, "--port", port]
        arguments += ["--context-length", self.args.context_length]
        if system == "vllm":
            arguments += ["--vllm-version", self.args.vllm_version]
        else:
            arguments += ["--data-dir", self.args.data_dir]
        if options:
            arguments += ["--", *shlex.split(options)]
        command = own_command("serve", *arguments)
        return self.runner.server(f"{system}-{self.model.label}", command, port, ready)

    def _akv(self):
        """Prepare the server that measures.

        Returns:
            A context manager in which AKV runs.
        """
        return self._server("akv", self.args.akv_port, "/health", self.args.akv_options)

    def _vllm(self):
        """Prepare the server that the agents use.

        Returns:
            A context manager in which vLLM runs.
        """
        return self._server("vllm", self.args.vllm_port, "/v1/models", self.args.vllm_options)

    def run(self) -> None:
        """Do all chosen steps that are not done yet.

        Raises:
            RunError: If a step fails, or if the model fails the known tasks.
        """
        # The known tasks come first. They need no trajectories, and they show whether AKV
        # and the model work before hours are spent on the recording.
        if "known" in self.args.steps and not self.known.exists():
            with self._akv():
                self._known()
        if self.known.exists() and {"record", "measure"} & set(self.args.steps):
            problems = check_known(json.loads(self.known.read_text()))
            if problems and not self.args.ignore_known:
                raise RunError(
                    f"{self.model.label} fails tasks with a known answer:\n  "
                    + "\n  ".join(problems)
                    + "\nLook into this first, or continue with --ignore-known."
                )
        if pending := self._pending("record"):
            with self._vllm():
                for benchmark in pending:
                    self._record(benchmark)
        measure, latency = self._pending("measure"), self._pending("latency")
        if measure or latency:
            with self._akv():
                for benchmark in measure:
                    self._measure(benchmark)
                # Afterwards and alone: a request is timed while nothing else runs.
                for benchmark in latency:
                    self._latency(benchmark)
        for benchmark in self._pending("evaluate"):
            self._evaluate(benchmark)
        if "report" in self.args.steps:
            for benchmark in self.benchmarks:
                self._report(benchmark)

    def _known(self) -> None:
        """Run the known tasks. AKV has to run."""
        arguments = [self.model.argument, self.known, "--draws", self.args.draws]
        arguments += ["--server", f"http://localhost:{self.args.akv_port}"]
        arguments += ["--seed", self.args.seed]
        # A machine with room for more steps also has room for more of these short tasks.
        arguments += ["--workers", max(WORKERS, self.args.measure_workers)]
        self.runner.run(f"known-{self.model.label}", own_command("known", *arguments))

    def _trajectories(self, benchmark: Benchmark) -> Path:
        """Name the directory of the trajectories.

        Args:
            benchmark: The benchmark to run.

        Returns:
            The path of the directory.
        """
        return self.out / "trajectories" / f"{benchmark.name}-{self.model.label}"

    def _record(self, benchmark: Benchmark) -> None:
        """Record the agents on a benchmark, and check the result. vLLM has to run.

        Args:
            benchmark: The benchmark to run.
        """
        name = f"{benchmark.name}-{self.model.label}"
        job, out = self._job(benchmark), self._trajectories(benchmark)
        tasks = benchmark.prepare(job)
        proxy = ["--model", self.model.argument, "--benchmark", benchmark.name, "--tasks", tasks]
        proxy += ["--out", out, "--port", self.args.proxy_port]
        proxy += ["--server", f"http://localhost:{self.args.vllm_port}/v1"]
        command, port = own_command("proxy", *proxy), self.args.proxy_port

        def count() -> tuple[int | None, str]:
            """Count what the agents have done so far.

            Returns:
                The finished tasks, and a text with the recorded model calls.
            """
            return benchmark.finished(job), f"{len(list(out.glob('*/*.json.gz')))} model calls"

        with (
            self.runner.server(f"proxy-{name}", command, port, "/v1/models"),
            self.runner.counting(self.args.tasks or None, count),
        ):
            benchmark.record(job, tasks)
        self.runner.run(f"check-{name}", own_command("check", out))
        self._finish(f"record-{name}")

    def _measure(self, benchmark: Benchmark) -> None:
        """Measure the recorded steps of a benchmark. AKV has to run.

        Args:
            benchmark: The benchmark to run.
        """
        name = f"{benchmark.name}-{self.model.label}"
        arguments = [self._trajectories(benchmark), self.out / "results" / name]
        arguments += ["--server", f"http://localhost:{self.args.akv_port}"]
        for option in ("draws", "seed", "max_tokens", "context_length"):
            arguments += [f"--{option.replace('_', '-')}", getattr(self.args, option)]
        if self.args.steps_per_task:
            arguments += ["--steps-per-task", self.args.steps_per_task]
        arguments += ["--workers", self.args.measure_workers]
        arguments += ["--analyses", *self.args.analyses]
        self.runner.run(f"measure-{name}", own_command("measure", *arguments))
        self._finish(f"measure-{name}")

    def _latency(self, benchmark: Benchmark) -> None:
        """Time the restore of a cache on steps of a benchmark. AKV has to run.

        Args:
            benchmark: The benchmark to run.
        """
        name = f"{benchmark.name}-{self.model.label}"
        arguments = [self._trajectories(benchmark), self.out / "latency" / name]
        arguments += ["--server", f"http://localhost:{self.args.akv_port}"]
        self.runner.run(f"latency-{name}", own_command("latency", *arguments))
        self._finish(f"latency-{name}")

    def _evaluate(self, benchmark: Benchmark) -> None:
        """Evaluate the tasks of a benchmark, and store the outcomes.

        Args:
            benchmark: The benchmark to run.
        """
        outcomes = benchmark.evaluate(self._job(benchmark))
        if self.runner.dry or outcomes is None:
            return
        missing = attach(self._trajectories(benchmark), outcomes)
        solved = sum(outcome["success"] is True for outcome in outcomes.values())
        print(f"{benchmark.name}: {solved} of {len(outcomes)} evaluated tasks are solved")
        if missing:
            print(f"  without an outcome: {', '.join(missing)}")
        self._finish(f"evaluate-{benchmark.name}-{self.model.label}")

    def _report(self, benchmark: Benchmark) -> None:
        """Write and print the report of a benchmark.

        Args:
            benchmark: The benchmark to run.
        """
        name = f"{benchmark.name}-{self.model.label}"
        arguments = [self.out / "results" / name]
        if self.known.exists() or self.runner.dry:
            arguments += ["--known", self.known]
        _run_and_show(self.runner, f"report-{name}", own_command("report", *arguments))


def _run_and_show(runner: Runner, name: str, command: list[str]) -> None:
    """Run a program and print its output.

    Args:
        runner: Runs the program.
        name: The name of the log file, which is written anew.
        command: The command as a list.
    """
    log = runner.logs / f"{name}.log"
    if not runner.dry:
        log.unlink(missing_ok=True)
    runner.run(name, command)
    if not runner.dry:
        print(f"\n{read_log(log)}")


def _version() -> dict:
    """Describe the version of this repository.

    Returns:
        The `commit`, and the `changed_files` that were not committed.
    """

    def git(*arguments) -> str:
        """Run git in this repository.

        Args:
            *arguments: The arguments of git.

        Returns:
            What it printed.
        """
        command = ["git", "-C", str(paths.ROOT), *arguments]
        return subprocess.run(command, capture_output=True, text=True).stdout.strip()

    changed = git("status", "--short", "--untracked-files=no").splitlines()
    return {"commit": git("rev-parse", "HEAD"), "changed_files": changed}


def _tasks(value: str) -> int:
    """Read the number of tasks. This is the type of an option.

    Args:
        value: The text of the option: a number, or "all".

    Returns:
        The number, where 0 stands for all.

    Raises:
        ValueError: If it is no whole number or less than 1.
    """
    if value == "all":
        return 0
    if int(value) < 1:
        raise ValueError
    return int(value)


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """Read and check the options.

    Args:
        arguments: The options. Those of the process if None.

    Returns:
        The options, with the models as `ModelConfig`.

    Raises:
        SystemExit: If an option is wrong.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention run",
        description="Run the whole experiment, or some of its steps.",
        epilog="The models are the files in configs/models.",
    )
    what = parser.add_argument_group("what to run").add_argument
    what("--models", nargs="+", required=True, metavar="MODEL", help="names or .yaml files")
    what("--tasks", type=_tasks, required=True, help="a number per benchmark, or all")
    what("--benchmarks", nargs="+", choices=benchmarks(), default=list(benchmarks()))
    what("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    what("--name", default="main", help="the directory in RESULTS_DIR (default: main)")
    what("--dry-run", action="store_true", help="print the commands and run nothing")
    how = parser.add_argument_group("the measurement").add_argument
    how("--analyses", nargs="*", choices=ANALYSES, default=list(ANALYSES))
    how("--draws", type=int, default=16, help="per condition (default: 16)")
    how("--steps-per-task", type=positive, help="random steps of every task (default: all)")
    how("--seed", type=int, default=0, help="of everything that is chosen at random")
    how("--max-tokens", type=int, default=10_000, help="of one output (default: 10000)")
    how("--ignore-known", action="store_true", help="go on even if the known tasks fail")
    where = parser.add_argument_group("the machine").add_argument
    where("--workers", type=int, default=8, help="agents at the same time (default: 8)")
    where("--measure-workers", type=positive, default=4, help="steps at the same time (default: 4)")
    where("--price", type=float, help="of the machine per hour in dollars, to show the costs")
    where("--context-length", type=int, default=CONTEXT_LENGTH, help="default: %(default)s")
    where("--data-dir", type=Path, default=paths.DATA, help="downloads, default: data/")
    where("--results-dir", type=Path, default=paths.RESULTS, help="default: results/")
    where("--vllm-version", default=VLLM_VERSION, help="default: %(default)s")
    where("--vllm-options", default="", help='such as --vllm-options="--tensor-parallel-size 2"')
    where("--akv-options", default="", help="options of SGLang, in the same way")
    for name, port in (*PORTS.items(), ("proxy", 8100), ("search", 8080)):
        where(f"--{name}-port", type=int, default=port, help="default: %(default)s")
    args = parser.parse_args(arguments)
    try:
        args.models = [find_config(model) for model in args.models]
    except ConfigError as error:
        parser.error(str(error))
    if len({model.label for model in args.models}) != len(args.models):
        parser.error("two models have the same name")
    if args.draws < 2:
        parser.error("a distribution needs at least 2 draws")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if Path(args.name).name != args.name or args.name in ("", ".", ".."):
        parser.error("--name is the name of a directory")
    args.data_dir = args.data_dir.resolve()
    args.results_dir = args.results_dir.resolve()
    return args


def _prepare(args: argparse.Namespace, out: Path) -> None:
    """Check the machine and the settings, and store how the run was started.

    Args:
        args: The options of `kv-retention run`.
        out: Directory of the run.

    Raises:
        RunError: If something is missing, or if the run was started with other settings.
    """
    checks = doctor.examine(args.steps, [benchmarks()[name] for name in args.benchmarks])
    if missing := [f"{c.name}: {c.problem}" for c in checks if c.problem]:
        raise RunError("this machine is missing\n  " + "\n  ".join(missing))
    try:
        start_results(out, {name: getattr(args, name) for name in SETTINGS})
    except ValueError as error:
        raise RunError(f"{error}. Choose another --name.") from error
    (out / "commands").mkdir(exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H-%M-%S")
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # The whole content of the model files, which can change later.
    options["models"] = {m.label: m.path.read_text(encoding="utf-8") for m in args.models}
    write_json(out / "commands" / f"{started}.json", options | _version())


def main(arguments: list[str] | None = None) -> None:
    """Run the experiment for every model, and compare the models.

    Args:
        arguments: The options. Those of the process if None.

    Raises:
        SystemExit: If the run cannot continue.
    """
    args = parse_arguments(arguments)
    out = args.results_dir / args.name
    runner = Runner(out / "logs", dry=args.dry_run)
    # A closed terminal or a stopped job must stop the servers too.
    for sign in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sign, lambda number, frame: sys.exit(128 + number))
    try:
        if not args.dry_run:
            _prepare(args, out)
        for model in args.models:
            Experiment(args, model, runner, out).run()
        if "report" in args.steps:
            _run_and_show(runner, "summary", own_command("summary", out))
        if spent := times.total_times(times.load_times(out)):
            print(f"\nTime over all starts:\n\n{times.make_table(spent, args.price)}")
    except RunError as error:
        sys.exit(f"\nSTOPPED: {error}\n\nThe same command continues the run.")


if __name__ == "__main__":
    main()
