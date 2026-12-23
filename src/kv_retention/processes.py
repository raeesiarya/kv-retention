"""Running programs and servers, with their output in log files."""

import os
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from kv_retention import paths


def own_command(name: str, *arguments) -> list[str]:
    """A command of this package, `kv-retention NAME ...`, in the same environment."""
    return [sys.executable, "-m", "kv_retention", name, *map(str, arguments)]


def readable(command: list[str], cwd: Path) -> str:
    """The command as one would type it in the repository."""
    own = own_command("")[:-1]
    if command[: len(own)] == own:
        command = ["kv-retention", *command[len(own) :]]
    if cwd != paths.ROOT:
        return f"cd {shlex.quote(str(cwd))} && {shlex.join(command)}"
    return shlex.join(part.removeprefix(f"{paths.ROOT}/") for part in command)


class RunError(RuntimeError):
    """The run cannot continue."""


def _port_is_open(port: int) -> bool:
    with socket.socket() as connection:
        connection.settimeout(1)
        return connection.connect_ex(("127.0.0.1", port)) == 0


def _answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=10):
            return True
    except OSError:  # also the HTTP errors of a server that is still loading
        return False


def _end_of(log: Path, lines: int = 15) -> str:
    return "\n".join(log.read_text(errors="replace").splitlines()[-lines:])


def _start(command: list[str], log: Path, cwd: Path) -> subprocess.Popen:
    """In a process group of its own, so that the whole program can be stopped."""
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
    for sign in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sign)
        except (ProcessLookupError, PermissionError):  # the group is gone
            break
        try:
            process.wait(patience)
        except subprocess.TimeoutExpired:
            pass
    process.wait()


class Runner:
    """Runs programs with their output in log files, or only prints them."""

    def __init__(self, logs: Path, dry: bool = False, timeout: float = 7200, poll: float = 1):
        self.logs, self.dry, self.timeout, self.poll = logs, dry, timeout, poll
        self.servers: dict[str, tuple[subprocess.Popen, Path]] = {}

    def _show(self, command: list[str], log: Path, cwd: Path) -> None:
        if self.dry:
            print(f"\n# {log.stem}\n{readable(command, cwd)}")
        else:
            print(f"{time.strftime('%H:%M:%S')} {log.stem}  (output in {log})", flush=True)

    def _check_servers(self) -> None:
        for name, (process, log) in self.servers.items():
            if process.poll() is not None:
                raise RunError(f"the server {name} stopped. The end of {log}:\n{_end_of(log)}")

    def run(self, name: str, command: list[str], cwd: Path | None = None) -> None:
        self.run_all({name: command}, cwd)

    def run_all(self, commands: dict[str, list[str]], cwd: Path | None = None) -> None:
        """Run programs at the same time. Raises if one fails, or if a server stops while they
        run: the agents would go on to the next task without a model."""
        cwd = cwd or paths.ROOT
        logs = {name: self.logs / f"{name}.log" for name in commands}
        for name, command in commands.items():
            self._show(command, logs[name], cwd)
        if self.dry:
            return
        processes: dict[str, subprocess.Popen] = {}
        try:
            for name, command in commands.items():
                processes[name] = _start(command, logs[name], cwd)
            while any(process.poll() is None for process in processes.values()):
                self._check_servers()
                self._check_programs(processes, logs)
                time.sleep(self.poll)
        finally:
            for process in processes.values():
                _stop(process)
        self._check_programs(processes, logs)

    @staticmethod
    def _check_programs(processes: dict[str, subprocess.Popen], logs: dict[str, Path]) -> None:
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
        """A server that runs inside of the `with`. It is ready when `path` answers, or
        without one when the port is open."""
        log, cwd = self.logs / f"{name}.log", cwd or paths.ROOT
        self._show(command, log, cwd)
        if self.dry:
            yield
            return
        if _port_is_open(port):
            raise RunError(f"port {port} is in use, so {name} cannot start")
        process = _start(command, log, cwd)
        self.servers[name] = process, log
        try:
            end = time.time() + self.timeout
            while not (_answers(f"http://localhost:{port}{path}") if path else _port_is_open(port)):
                self._check_servers()
                if time.time() > end:
                    raise RunError(f"{name} did not start in time, see {log}")
                time.sleep(self.poll)
            yield
        finally:
            del self.servers[name]
            _stop(process)
