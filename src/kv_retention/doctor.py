"""Check what this machine is missing for a run.

    kv-retention doctor
    kv-retention doctor --steps record --benchmarks swebench

Without options it checks for all steps and benchmarks.
"""

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from kv_retention import paths

STEPS = ("known", "record", "measure", "latency", "evaluate", "report")


@dataclass(frozen=True)
class Check:
    """The result of one check."""

    name: str
    problem: str | None  # None if all is well
    detail: str = ""


def _output(*command: str, text: str = "") -> tuple[bool, str]:
    """Run a program that only reports something.

    Args:
        *command: The program and its arguments.
        text: Its standard input.

    Returns:
        Whether it succeeded, and what it printed. A program that is missing or takes more than a
        minute has failed.
    """
    if not shutil.which(command[0]):
        return False, ""
    try:
        done = subprocess.run(command, input=text, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False, ""
    return done.returncode == 0, done.stdout + done.stderr


def _program(name: str, problem: str) -> Check:
    """Check that a program is installed.

    Args:
        name: The name of the program.
        problem: What to say if it is missing.

    Returns:
        The result of the check.
    """
    path = shutil.which(name)
    return Check(name, None if path else problem, path or "")


def gpu_names() -> list[str]:
    """List the NVIDIA GPUs.

    Returns:
        The name and memory of every GPU. Empty without a driver.
    """
    works, text = _output("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    return [line.strip() for line in text.splitlines() if line.strip()] if works else []


def _gpu() -> Check:
    """Check that there is an NVIDIA GPU.

    Returns:
        The result of the check.
    """
    names = gpu_names()
    problem = None if names else "no NVIDIA GPU was found (nvidia-smi)"
    return Check("NVIDIA GPU", problem, "; ".join(names))


def _docker() -> Check:
    """Check that Docker is installed, runs, and can be used by this user.

    Returns:
        The result of the check.
    """
    if not shutil.which("docker"):
        return Check("Docker", "not installed, see https://docs.docker.com/engine/install")
    problem = "installed, but it does not run or this user may not use it (docker info)"
    return Check("Docker", None if _output("docker", "info")[0] else problem)


def java_version(text: str) -> int:
    """Read the major version from the output of `javac -version`.

    Args:
        text: The output, such as `javac 21.0.2`. Old versions are called 1.8.

    Returns:
        The version, or 0 if there is none in the text.
    """
    found = re.search(r"javac (?:1\.)?(\d+)", text)
    return int(found.group(1)) if found else 0


def _java() -> Check:
    """Check that the Java development kit is installed, in version 21 or later.

    The search of BrowseComp-Plus finds Java through its compiler, so `java` alone is not enough.

    Returns:
        The result of the check.
    """
    works, text = _output("javac", "-version")
    version = java_version(text) if works else 0
    problem = None if version >= 21 else f"the JDK 21 is needed (javac), found {version or 'none'}"
    return Check("Java 21 JDK", problem, str(version))


def _compiler() -> Check:
    """Check that one of the usual compilers knows C++20.

    Returns:
        The result of the check.
    """
    program = "#include <concepts>\nstatic_assert(std::integral<int>);\nint main() {}\n"
    options = ("-std=c++20", "-fsyntax-only", "-x", "c++", "-")
    for name in ("c++", "g++", "clang++"):
        if _output(name, *options, text=program)[0]:
            return Check("C++20 compiler", None, name)
    return Check("C++20 compiler", "none was found, install for example g++ 11 or later")


def _cuda() -> Check:
    """Check that there is a CUDA toolkit, with which AKV compiles its kernels when it starts.

    AKV looks for it in the same places. The CUDA files of the Python packages are not enough,
    since they have no libraries to link with.

    Returns:
        The result of the check.
    """
    found = shutil.which("nvcc")
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    home = Path(home or (Path(found).parents[1] if found else "/usr/local/cuda"))
    works, text = _output(str(home / "bin" / "nvcc"), "--version")
    version = re.search(r"release (\d+)", text) if works else None
    problem = None
    if not version or int(version.group(1)) != 13:
        problem = f"CUDA 13 is needed in {home}, for example the package cuda-toolkit-13-0"
    return Check("CUDA toolkit", problem, str(home))


def _packages() -> Check:
    """Check that the Python packages of the extra `gpu` are installed.

    Returns:
        The result of the check.
    """
    missing = [n for n in ("torch", "tvm_ffi") if importlib.util.find_spec(n) is None]
    # A program, which tvm_ffi starts
    missing += [] if shutil.which("ninja") else ["ninja"]
    problem = f"{', '.join(missing)} missing, run: uv sync --extra gpu" if missing else None
    return Check("Python packages for the GPU", problem)


def _submodule(name: str) -> Check:
    """Check that a submodule was downloaded.

    Args:
        name: Its directory in third_party.

    Returns:
        The result of the check.
    """
    directory = paths.THIRD_PARTY / name
    there = directory.is_dir() and any(directory.iterdir())
    problem = None if there else f"run: git submodule update --init third_party/{name}"
    return Check(f"third_party/{name}", problem)


CHECKS: dict[str, Callable[[], Check]] = {
    "uv": lambda: _program("uv", "not installed, see https://docs.astral.sh/uv"),
    "git": lambda: _program("git", "not installed"),
    "gpu": _gpu,
    "docker": _docker,
    "java": _java,
    "rust": lambda: _program("cargo", "Rust is not installed, see https://rustup.rs"),
    "c++": _compiler,
    "cuda": _cuda,
    "packages": _packages,
}
AKV = ("gpu", "git", "rust", "c++", "cuda", "packages", "submodule:AKV")


def requirements(steps: Iterable[str], benchmarks: Iterable) -> list[str]:
    """List what some steps of a run need.

    Args:
        steps: Names from `STEPS`.
        benchmarks: The benchmarks of the run.

    Returns:
        Names from `CHECKS`, or `submodule:NAME`, without repetition.
    """
    needed = ["uv"]
    if {"known", "measure", "latency"} & set(steps):
        needed += AKV
    if "record" in steps:
        needed += ["gpu", *(r for b in benchmarks for r in b.requirements)]
    if "evaluate" in steps:
        needed += [r for b in benchmarks for r in b.evaluation_requirements]
    return list(dict.fromkeys(needed))


def examine(steps: Iterable[str], benchmarks: Iterable) -> list[Check]:
    """Check everything that some steps of a run need.

    Args:
        steps: Names from `STEPS`.
        benchmarks: The benchmarks of the run.

    Returns:
        One result per requirement.
    """
    return [
        _submodule(name.removeprefix("submodule:"))
        if name.startswith("submodule:")
        else CHECKS[name]()
        for name in requirements(steps, benchmarks)
    ]


def main(arguments: list[str] | None = None) -> None:
    """Print what is there and what is missing.

    Args:
        arguments: The options. Those of the process if None.

    Raises:
        SystemExit: Always, with status 1 if something is missing.
    """
    from kv_retention.benchmarks import benchmarks

    parser = argparse.ArgumentParser(
        prog="kv-retention doctor", description="Check what this machine is missing for a run."
    )
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=list(STEPS))
    parser.add_argument("--benchmarks", nargs="+", choices=benchmarks(), default=list(benchmarks()))
    args = parser.parse_args(arguments)
    checks = examine(args.steps, [benchmarks()[name] for name in args.benchmarks])
    for check in checks:
        mark, text = ("MISSING", check.problem) if check.problem else ("ok", check.detail)
        print(f"{mark:8} {check.name:28} {text}".rstrip())
    missing = sum(check.problem is not None for check in checks)
    print(f"\n{missing} things are missing." if missing else "\nEverything is there.")
    sys.exit(1 if missing else 0)
