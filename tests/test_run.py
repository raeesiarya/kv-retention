"""run.py with small programs in the place of the servers, the agents and the measurement."""

import json
import shlex
import signal
import socket
import sys
import time

import pytest

from kv_retention import paths, processes, run
from kv_retention.benchmarks.base import Benchmark
from kv_retention.trajectories.store import ModelCall, save_call

SERVER = """
import http.server, pathlib, sys, time
with open("{events}", "a") as stream:
    stream.write("start {name}\\n")
if "--broken" in sys.argv:
    sys.exit("out of memory")
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ready = time.time() > started + 0.3
        self.send_response(200 if ready else 503)
        self.end_headers()
    def log_message(self, *args):
        pass
started = time.time()
server = http.server.ThreadingHTTPServer(("127.0.0.1", {port}), Handler)
server.timeout = 0.05
while not ("--dies" in sys.argv and pathlib.Path("{recording}").exists()):
    server.handle_request()
sys.exit("the server died")
"""
AGENT = """
import pathlib, sys, time, urllib.request
urllib.request.urlopen("http://127.0.0.1:{port}/v1/models")
with open(r"{events}", "a") as stream:
    stream.write("agent " + " ".join(sys.argv[1:]) + "\\n")
pathlib.Path(r"{recording}").touch()
time.sleep({seconds})
"""
MODULE = """
import json, pathlib, sys
name, *arguments = sys.argv[1:]
with open(r"{events}", "a") as stream:
    stream.write(name + "\\n")
if name == "known":
    right = dict(new={new}, text=0, kv=0, full=1)
    expected = dict(new=False, text=False, kv=False, full=True)
    known = dict(answers=dict(raw=dict(right=right, expected=expected)))
    pathlib.Path(arguments[1]).write_text(json.dumps(known))
if name == "{failing}":
    sys.exit("something is wrong")
print("output of", name)
"""


def free_port() -> int:
    """Find a port that nothing uses.

    Returns:
        The port.
    """
    with socket.socket() as connection:
        connection.bind(("127.0.0.1", 0))
        return connection.getsockname()[1]


class FakeBenchmark(Benchmark):
    """One small program as the agent."""

    name = "fake"

    def prepare(self, job):
        """Name a file with tasks, which nothing reads.

        Args:
            job: The benchmark with one model.

        Returns:
            The path of the file.
        """
        return job.shared / "tasks.tsv"

    def record(self, job, tasks):
        """Run the program that stands for the agent.

        Args:
            job: The benchmark with one model.
            tasks: The file from `prepare`.
        """
        command = [sys.executable, str(paths.ROOT / "agent.py"), str(job.tasks), job.model.name]
        job.runner.run(f"record-{self.name}-{job.model.label}", command)

    def evaluate(self, job):
        """Solve the only task.

        Args:
            job: The benchmark with one model.

        Returns:
            The outcome of the task.
        """
        return {"t": {"success": True, "status": "resolved"}}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Create a repository in which every program only writes down that it ran.

    Args:
        tmp_path: A directory for this test.
        monkeypatch: Replaces attributes for this test.

    Returns:
        The repository, with functions to change and to start it.
    """
    events = tmp_path / "events"
    ports = {name: free_port() for name in ("vllm", "akv", "proxy")}
    values = {"events": events, "recording": tmp_path / "recording"}

    def write(new=0, failing="", seconds=0):
        """Write the programs.

        Args:
            new: How often New is right in the known task.
            failing: The command that fails.
            seconds: How long the agent takes.
        """
        for name, port in ports.items():
            text = SERVER.format(name=name, port=port, **values)
            (tmp_path / f"{name}.py").write_text(text)
        agent = AGENT.format(port=ports["proxy"], seconds=seconds, **values)
        (tmp_path / "agent.py").write_text(agent)
        (tmp_path / "module.py").write_text(MODULE.format(events=events, new=new, failing=failing))

    def own_command(name, *arguments):
        """Name the small program for a command of this package.

        Args:
            name: The command.
            *arguments: Its arguments.

        Returns:
            The command as a list.
        """
        if name in ("serve", "proxy"):
            file = f"{arguments[0] if name == 'serve' else name}.py"
        else:
            file, arguments = "module.py", (name, *arguments)
        return [sys.executable, str(tmp_path / file), *map(str, arguments)]

    class QuickRunner(processes.Runner):
        """A runner that looks at the programs more often."""

        def __init__(self, logs, dry=False):
            """Create a runner.

            Args:
                logs: Directory of the log files.
                dry: Whether to run nothing.
            """
            super().__init__(logs, dry, timeout=20, poll=0.05)

    monkeypatch.setattr(paths, "ROOT", tmp_path)
    monkeypatch.setattr(run, "Runner", QuickRunner)
    monkeypatch.setattr(run, "own_command", own_command)
    monkeypatch.setattr(run, "benchmarks", lambda: {"fake": FakeBenchmark()})
    monkeypatch.setattr(run.doctor, "examine", lambda *_: [])
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    write()

    class World:
        """What the tests see of the repository."""

        def __init__(self):
            """Collect what the tests need."""
            self.write, self.ports = write, ports
            self.out = tmp_path / "results/pilot"

        def start(self, *arguments):
            """Start a run.

            Args:
                *arguments: More options of `kv-retention run`.

            Returns:
                The events of this start only.
            """
            events.write_text("")
            options = [*SMALL, "--data-dir", str(tmp_path / "data")]
            options += ["--results-dir", str(tmp_path / "results")]
            options += [f"--{name}-port={port}" for name, port in ports.items()]
            # What the proxy would record. The outcomes are attached to it.
            call = ModelCall(0, 0.0, 1.0, {}, {}, {})
            save_call(self.out / "trajectories/fake-gpt-oss-20b/t", call)
            try:
                run.main([*options, *arguments])
            finally:
                assert not any(map(processes._port_is_open, ports.values())), "a server still runs"
            return events.read_text().splitlines()

        def events(self):
            """Read the events of the latest start.

            Returns:
                One line per program that ran.
            """
            return events.read_text().splitlines()

    return World()


SMALL = ["--models", "gpt-oss-20b", "--tasks", "5", "--name", "pilot"]
RECORDED = ["start vllm", "start proxy", "agent 5 openai/gpt-oss-20b", "check"]


def test_the_whole_run_and_a_second_start(world, capsys):
    """Run all steps in order, and repeat only the reports at the second start.

    Args:
        world: A repository with small programs instead of the real ones.
        capsys: Captures what is printed.
    """
    assert world.start() == [
        *("start akv", "known"),
        *RECORDED,
        *("start akv", "measure", "latency"),
        *("report", "summary"),
    ]
    out = capsys.readouterr().out
    assert "output of report" in out and "output of summary" in out
    assert "1 of 1 evaluated tasks are solved" in out
    assert "Time over all starts" in out and "record-fake-gpt-oss-20b  done in" in out
    entries = map(json.loads, (world.out / "logs/times.jsonl").read_text().splitlines())
    assert [entry["name"] for entry in entries if entry["done"]] == [
        *("start-akv-gpt-oss-20b", "known-gpt-oss-20b"),
        *("start-vllm-gpt-oss-20b", "start-proxy-fake-gpt-oss-20b"),
        *("record-fake-gpt-oss-20b", "check-fake-gpt-oss-20b"),
        *("start-akv-gpt-oss-20b", "measure-fake-gpt-oss-20b", "latency-fake-gpt-oss-20b"),
        *("report-fake-gpt-oss-20b", "summary"),
    ]
    (command,) = (world.out / "commands").glob("*.json")
    stored = json.loads(command.read_text())
    assert stored["tasks"] == 5 and "openai/gpt-oss-20b" in stored["models"]["gpt-oss-20b"]
    outcome = world.out / "trajectories/fake-gpt-oss-20b/t/outcome.json"
    assert json.loads(outcome.read_text())["success"] is True
    # Nothing is measured twice, only the reports are written again.
    assert world.start() == ["report", "summary"]
    with pytest.raises(SystemExit, match=r"other settings: draws. Choose another --name"):
        world.start("--draws", "4")


def test_a_failed_step_is_repeated(world):
    """Continue with the step that failed.

    Args:
        world: A repository with small programs instead of the real ones.
    """
    world.write(failing="measure")
    with pytest.raises(SystemExit, match=r"measure-fake-gpt-oss-20b failed(.|\n)*is wrong"):
        world.start()
    world.write()
    assert world.start() == ["start akv", "measure", "latency", "report", "summary"]
    # A step that is added to a finished run starts the server for itself only.
    (world.out / "done" / "latency-fake-gpt-oss-20b").unlink()
    assert world.start() == ["start akv", "latency", "report", "summary"]


def test_known_tasks_stop_the_run(world):
    """Stop before the recording if New knows the code, unless told to go on.

    Args:
        world: A repository with small programs instead of the real ones.
    """
    world.write(new=1)
    with pytest.raises(SystemExit, match=r"raw: New is right in 100.0%"):
        world.start()
    assert world.events() == ["start akv", "known"]
    assert world.start("--ignore-known")[-1] == "summary"


def test_a_server_that_does_not_start(world):
    """Show the end of the log of the server.

    Args:
        world: A repository with small programs instead of the real ones.
    """
    with pytest.raises(SystemExit, match=r"akv-gpt-oss-20b stopped(.|\n)*out of memory"):
        world.start("--akv-options=--broken")


def test_a_server_that_stops_during_the_recording(world):
    """Stop the agents, which would fail at every task that is left.

    Args:
        world: A repository with small programs instead of the real ones.
    """
    world.write(seconds=60)
    started = time.time()
    with pytest.raises(SystemExit, match=r"vllm-gpt-oss-20b stopped(.|\n)*the server died"):
        world.start("--vllm-options=--dies")
    assert time.time() - started < 30
    assert not list(world.out.glob("done/record*"))


def test_a_port_in_use(world):
    """Refuse to start a server on a port that something else uses.

    Args:
        world: A repository with small programs instead of the real ones.
    """
    with socket.socket() as other:
        other.bind(("127.0.0.1", 0))
        other.listen()
        with pytest.raises(SystemExit, match="is in use"):
            world.start(f"--akv-port={other.getsockname()[1]}")


def test_missing_programs_stop_the_run(world, monkeypatch):
    """Start nothing if the machine is missing something.

    Args:
        world: A repository with small programs instead of the real ones.
        monkeypatch: Replaces attributes for this test.
    """
    missing = [run.doctor.Check("Docker", "not installed")]
    monkeypatch.setattr(run.doctor, "examine", lambda *_: missing)
    with pytest.raises(SystemExit, match="Docker: not installed"):
        world.start()
    assert world.events() == []


def test_a_dry_run(monkeypatch, capsys, tmp_path):
    """Print the commands of all models and benchmarks, and write nothing.

    Args:
        monkeypatch: Replaces attributes for this test.
        capsys: Captures what is printed.
        tmp_path: A directory for this test.
    """
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    names = ["gpt-oss-20b", "Qwen3-30B-A3B-Thinking-2507", "Tongyi-DeepResearch-30B-A3B"]
    models = ["--models", *names]
    options = [*models, "--tasks", "50", "--workers", "2", "--data-dir", str(tmp_path)]
    options += ["--results-dir", str(tmp_path / "results")]
    run.main(
        [
            *options,
            "--proxy-port",
            "1234",
            "--search-port",
            "4321",
            "--measure-workers",
            "12",
            "--dry-run",
        ]
    )
    lines = capsys.readouterr().out.splitlines()
    assert not list(tmp_path.iterdir())
    (gpt,) = (line for line in lines if "oss_client.py" in line)
    assert "--searcher-type bm25" in gpt and "http://localhost:1234/v1" in gpt
    qwen = [line for line in lines if "qwen_client.py" in line]
    assert len(qwen) == 4 and all("--mcp-url http://127.0.0.1:4321/mcp" in q for q in qwen)
    assert sum("mcp_server.py" in line for line in lines) == 2
    agents = [line for line in lines if "mini-extra swebench" in line]
    assert len(agents) == 3 and all("--shuffle --slice 0:50" in a for a in agents)
    assert all("api_base=http://localhost:1234/v1" in a for a in agents)
    assert sum(line.startswith("kv-retention serve akv") for line in lines) == 6
    assert sum("swebench.harness.run_evaluation" in line for line in lines) == 3
    measured = [line for line in lines if line.startswith("kv-retention measure")]
    assert len(measured) == 6 and all("--workers 12" in line for line in measured)
    timed = [line for line in lines if line.startswith("kv-retention latency")]
    assert len(timed) == 6 and all("/latency/" in line for line in timed)
    known = [line for line in lines if line.startswith("kv-retention known")]
    assert len(known) == 3 and all("--workers 12" in line for line in known)
    assert not any("evaluate-browsecomp" in line for line in lines)


def test_a_benchmark_without_an_evaluation(monkeypatch, tmp_path):
    """Do not mark the evaluation as done if there is none.

    Args:
        monkeypatch: Replaces attributes for this test.
        tmp_path: A directory for this test.
    """
    monkeypatch.setattr(signal, "signal", lambda *_: None)
    options = ["--models", "gpt-oss-20b", "--tasks", "5", "--data-dir", str(tmp_path)]
    options += ["--results-dir", str(tmp_path / "results")]
    options += ["--benchmarks", "browsecomp", "--steps", "evaluate"]
    run.main(options)
    assert (tmp_path / "results/main/done/evaluate-browsecomp-gpt-oss-20b").exists() is False


def test_arguments():
    """Read the options, and refuse wrong ones."""
    args = run.parse_arguments(["--models", "GPT-OSS-20b", "--tasks", "all"])
    assert (args.name, args.models[0].label, args.tasks) == ("main", "gpt-oss-20b", 0)
    twice = ["--models", "gpt-oss-20b", "openai/gpt-oss-20b", "--tasks", "5"]
    for wrong in (
        [],
        SMALL[:2],
        ["--models", "unknown", "--tasks", "5"],
        twice,
        [*SMALL, "--tasks", "0"],
        [*SMALL, "--name", "../x"],
        [*SMALL, "--draws", "1"],
        [*SMALL, "--workers", "0"],
    ):
        with pytest.raises(SystemExit):
            run.parse_arguments(wrong)


def test_the_script_of_the_paper():
    """Check that the options in scripts/paper.sh are valid, for each of its models."""
    script = (paths.ROOT / "scripts/paper.sh").read_text()
    options = script.split("kv-retention run", 2)[2].split('"$@"')[0].replace("\\\n", " ")
    models = script.split("for model in ", 1)[1].split(";", 1)[0].split()
    assert models == ["gpt-oss-20b", "Qwen3-30B-A3B-Thinking-2507", "Tongyi-DeepResearch-30B-A3B"]
    for model in models:
        args = run.parse_arguments([*shlex.split(options), "--models", model])
        assert [m.label for m in args.models] == [model]
        assert (args.name, args.tasks, len(args.benchmarks)) == ("paper", 25, 2)
