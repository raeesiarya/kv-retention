"""Running programs and servers, with their output in log files."""

import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager, suppress
from pathlib import Path

from kv_retention import paths
from kv_retention.progress import Count, Status, duration, read_log
from kv_retention.times import add_time


def own_command(name: str, *arguments) -> list[str]:
    """Build a command of this package, which runs in the same environment.

    Args:
        name: The command, as in `kv-retention NAME`.
        *arguments: Its arguments, which are converted to strings.

    Returns:
        The command as a list for `subprocess`.
    """
    return [sys.executable, "-m", "kv_retention", name, *map(str, arguments)]


def readable(command: list[str], cwd: Path) -> str:
    """Write a command as one would type it in the repository.

    Args:
        command: The command as a list.
        cwd: The directory it runs in.

    Returns:
        One line for the shell, with a `cd` if `cwd` is not the repository.
    """
    own = own_command("")[:-1]
    if command[: len(own)] == own:
        command = ["kv-retention", *command[len(own) :]]
    if cwd != paths.ROOT:
        return f"cd {shlex.quote(str(cwd))} && {shlex.join(command)}"
    return shlex.join(part.removeprefix(f"{paths.ROOT}/") for part in command)


class RunError(RuntimeError):
    """The run cannot continue."""


def _port_is_open(port: int) -> bool:
    """Check whether something listens on a port of this machine.

    Args:
        port: The port.

    Returns:
        Whether a connection is accepted.
    """
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def _answers(url: str) -> bool:
    """Check whether a server answers a request without an error.

    Args:
        url: The address to request.

    Returns:
        Whether it does.
    """
    try:
        with urllib.request.urlopen(url, timeout=10):
            return True
    except OSError:  # also the HTTP errors of a server that is still loading
        return False


def _end_of(log: Path, lines: int = 15) -> str:
    """Read the end of a log file.

    Args:
        log: The file.
        lines: The number of lines.

    Returns:
        The last lines.
    """
    return "\n".join(read_log(log).splitlines()[-lines:])


def _start(command: list[str], log: Path, cwd: Path) -> subprocess.Popen:
    """Start a program with its output in a log file.

    It gets a process group of its own, so that the whole program can be stopped.

    Args:
        command: The command as a list.
        log: The log file, which is continued if it exists.
        cwd: The directory the program runs in.

    Returns:
        The running process.
    """
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab") as stream:
        return subprocess.Popen(
            command,
            cwd=cwd,
            env=os.environ | {"PYTHONUNBUFFERED": "1"},
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def _stop(process: subprocess.Popen, patience: float = 60) -> None:
    """Stop a program and all processes it started.

    SIGKILL follows if SIGTERM takes too long.

    Args:
        process: The process from `_start`.
        patience: Seconds to wait after each signal.
    """
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sign)
        except (ProcessLookupError, PermissionError):  # the group is gone
            break
        with suppress(subprocess.TimeoutExpired):
            process.wait(patience)
    process.wait()


class Runner:
    """Runs programs with their output in log files, or only prints them."""

    def __init__(self, logs: Path, dry: bool = False, timeout: float = 7200, poll: float = 1):
        """Create a runner without any programs.

        Args:
            logs: Directory of the log files.
            dry: Whether to print the commands and run nothing.
            timeout: Seconds that a server may take to start.
            poll: Seconds between two looks at the programs.
        """
        self.logs, self.dry, self.timeout, self.poll = logs, dry, timeout, poll
        self.servers: dict[str, tuple[subprocess.Popen, Path]] = {}
        self._total: int | None = None
        self._count: Count | None = None

    @contextmanager
    def counting(self, total: int | None, count: Count):
        """Show the finished tasks while programs run inside of the `with`.

        Args:
            total: The number of tasks, or None if it is not known.
            count: Counts the finished tasks.

        Yields:
            Nothing.
        """
        self._total, self._count = total, count
        try:
            yield
        finally:
            self._total = self._count = None

    @contextmanager
    def _timed(self, name: str, status: Status):
        """Store and print how long something takes, and remove its status line.

        Args:
            name: What is timed.
            status: The line that is shown meanwhile.

        Yields:
            Nothing.
        """
        started, done = time.time(), False
        try:
            yield
            done = True
        finally:
            status.close()
            ended = time.time()
            add_time(self.logs, name, started, ended, done)
            if done:
                now = time.strftime("%H:%M:%S")
                print(f"{now} {name}  done in {duration(ended - started)}", flush=True)

    def _show(self, command: list[str], log: Path, cwd: Path) -> None:
        """Print what is started: the command in a dry run, and otherwise its log file.

        Args:
            command: The command as a list.
            log: Its log file.
            cwd: The directory it runs in.
        """
        if self.dry:
            print(f"\n# {log.stem}\n{readable(command, cwd)}")
        else:
            print(f"{time.strftime('%H:%M:%S')} {log.stem}  (output in {log})", flush=True)

    def _check_servers(self) -> None:
        """Check that all servers still run.

        Raises:
            RunError: If one has stopped.
        """
        for name, (process, log) in self.servers.items():
            if process.poll() is not None:
                raise RunError(f"the server {name} stopped. The end of {log}:\n{_end_of(log)}")

    def run(self, name: str, command: list[str], cwd: Path | None = None) -> None:
        """Run one program and wait for it, see `run_all`.

        Args:
            name: The name of the log file.
            command: The command as a list.
            cwd: The directory it runs in. The repository if None.
        """
        self.run_all({name: command}, cwd, name)

    def run_all(
        self, commands: dict[str, list[str]], cwd: Path | None = None, title: str | None = None
    ) -> None:
        """Run programs at the same time and wait for all of them.

        Args:
            commands: The commands by name. The name is also that of the log file.
            cwd: The directory they run in. The repository if None.
            title: The name of all of them together. That of the first one if None.

        Raises:
            RunError: If a program fails, or if a server stops while they run: the agents would go
                on to the next task without a model.
        """
        cwd = cwd or paths.ROOT
        logs = {name: self.logs / f"{name}.log" for name in commands}
        for name, command in commands.items():
            self._show(command, logs[name], cwd)
        if self.dry:
            return
        self.logs.mkdir(parents=True, exist_ok=True)
        title = title or next(iter(commands))
        status = Status(title, next(iter(logs.values())), self._total, self._count)
        processes: dict[str, subprocess.Popen] = {}
        with self._timed(title, status):
            try:
                for name, command in commands.items():
                    processes[name] = _start(command, logs[name], cwd)
                while any(process.poll() is None for process in processes.values()):
                    self._check_servers()
                    self._check_programs(processes, logs)
                    status.update()
                    time.sleep(self.poll)
            finally:
                for process in processes.values():
                    _stop(process)
            self._check_programs(processes, logs)

    @staticmethod
    def _check_programs(processes: dict[str, subprocess.Popen], logs: dict[str, Path]) -> None:
        """Check that no program has failed. Those that still run are fine.

        Args:
            processes: The programs by name.
            logs: Their log files by name.

        Raises:
            RunError: If one has failed.
        """
        for name, process in processes.items():
            if process.poll():
                raise RunError(f"{name} failed. The end of {logs[name]}:\n{_end_of(logs[name])}")

    @contextmanager
    def server(
        self,
        name: str,
        command: list[str],
        port: int,
        path: str | None = None,
        cwd: Path | None = None,
    ):
        """Run a server inside of the `with`.

        Args:
            name: The name of the log file.
            command: The command as a list.
            port: The port the server listens on.
            path: The server is ready when this path answers. Without one it is ready when the
                port is open.
            cwd: The directory it runs in. The repository if None.

        Yields:
            Nothing, once the server is ready.

        Raises:
            RunError: If the port is in use, or if the server stops or does not start in time.
        """
        log, cwd = self.logs / f"{name}.log", cwd or paths.ROOT
        self._show(command, log, cwd)
        if self.dry:
            yield
            return
        if _port_is_open(port):
            raise RunError(f"port {port} is in use, so {name} cannot start")
        self.logs.mkdir(parents=True, exist_ok=True)
        status = Status(f"start-{name}", log)
        process = _start(command, log, cwd)
        self.servers[name] = process, log
        try:
            with self._timed(f"start-{name}", status):
                end = time.time() + self.timeout
                while not (
                    _answers(f"http://localhost:{port}{path}") if path else _port_is_open(port)
                ):
                    self._check_servers()
                    if time.time() > end:
                        raise RunError(f"{name} did not start in time, see {log}")
                    status.update()
                    time.sleep(self.poll)
            yield
        finally:
            del self.servers[name]
            _stop(process)
