"""Check what this machine is missing for a run.

kv-retention doctor
kv-retention doctor --steps record --benchmarks swebench
"""

import argparse
import importlib.util
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from kv_retention import paths

STEPS = ("known", "record", "measure", "evaluate", "report")


@dataclass(frozen=True)
class Check:
    name: str
    problem: str | None  # None if all is well
    detail: str = ""


def _output(*command: str, text: str = "") -> tuple[bool, str]:
    """Whether a program succeeded, and what it printed."""
    if not shutil.which(command[0]):
        return False, ""
    try:
        done = subprocess.run(command, input=text, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return False, ""
    return done.returncode == 0, done.stdout + done.stderr


def _program(name: str, problem: str) -> Check:
    path = shutil.which(name)
    return Check(name, None if path else problem, path or "")


def gpu_names() -> list[str]:
    works, text = _output("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    return [line.strip() for line in text.splitlines() if line.strip()] if works else []


def gpu_count() -> int:
    return len(gpu_names())


def _gpu() -> Check:
    names = gpu_names()
    problem = None if names else "no NVIDIA GPU was found (nvidia-smi)"
    return Check("NVIDIA GPU", problem, "; ".join(names))


def _docker() -> Check:
    if not shutil.which("docker"):
        return Check("Docker", "not installed, see https://docs.docker.com/engine/install")
    problem = "installed, but it does not run or this user may not use it (docker info)"
    return Check("Docker", None if _output("docker", "info")[0] else problem)


def java_version(text: str) -> int:
    """From the output of java -version. Old ones are called 1.8."""
    found = re.search(r'version "(?:1\.)?(\d+)', text)
    return int(found.group(1)) if found else 0


def _java() -> Check:
    works, text = _output("java", "-version")
    version = java_version(text) if works else 0
    problem = None if version >= 21 else f"Java 21 is needed, found {version or 'none'}"
    return Check("Java 21", problem, str(version))


def _compiler() -> Check:
    program = "#include <concepts>\nstatic_assert(std::integral<int>);\nint main() {}\n"
    options = ("-std=c++20", "-fsyntax-only", "-x", "c++", "-")
    for name in ("c++", "g++", "clang++"):
        if _output(name, *options, text=program)[0]:
            return Check("C++20 compiler", None, name)
    return Check("C++20 compiler", "none was found, install for example g++ 11 or later")


def _packages() -> Check:
    missing = [n for n in ("torch", "tvm_ffi") if importlib.util.find_spec(n) is None]
    problem = f"{', '.join(missing)} missing, run: uv sync --extra gpu" if missing else None
    return Check("Python packages for the GPU", problem)


def _submodule(name: str) -> Check:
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
    "packages": _packages,
}
AKV = ("gpu", "git", "rust", "c++", "packages", "submodule:AKV")


def requirements(steps: Iterable[str], benchmarks: Iterable) -> list[str]:
    needed = ["uv"]
    if {"known", "measure"} & set(steps):
        needed += AKV
    if "record" in steps:
        needed += ["gpu", *(r for b in benchmarks for r in b.requirements)]
    if "evaluate" in steps:
        needed += [r for b in benchmarks for r in b.evaluation_requirements]
    return list(dict.fromkeys(needed))


def is_known(requirement: str) -> bool:
    return requirement in CHECKS or requirement.startswith("submodule:")


def examine(steps: Iterable[str], benchmarks: Iterable) -> list[Check]:
    return [
        _submodule(name.removeprefix("submodule:"))
        if name.startswith("submodule:")
        else CHECKS[name]()
        for name in requirements(steps, benchmarks)
    ]


def main(arguments: list[str] | None = None) -> None:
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
