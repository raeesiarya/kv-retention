"""The command `kv-retention`. Every command is the `main` of one module, which is only
imported when it is used: most of them need no torch."""

import importlib
import sys

from kv_retention import __version__

COMMANDS = {
    "run": ("run", "the whole experiment, or some of its steps"),
    "doctor": ("doctor", "check what this machine is missing"),
    "list": ("listing", "the models, benchmarks and chat formats"),
    "serve": ("serving.serve", "start a model in vLLM or AKV"),
    "proxy": ("trajectories.proxy", "record the model calls of an agent"),
    "check": ("trajectories.check", "check recorded trajectories"),
    "known": ("calibration.known", "run the tasks with a known answer"),
    "measure": ("measure.command", "measure the steps of recorded trajectories"),
    "replay": ("measure.replay", "replay one step and print the actions"),
    "report": ("analysis.report", "tables of one benchmark and model"),
    "summary": ("analysis.summary", "tables and figures of a whole run"),
}


def usage() -> str:
    lines = [f"  {name:10}{text}" for name, (_, text) in COMMANDS.items()]
    return "\n".join(
        [
            "usage: kv-retention COMMAND [options]",
            "",
            "Which part of its context does the next action of an LLM agent depend on?",
            "",
            *lines,
            "",
            "kv-retention COMMAND --help shows the options of a command.",
        ]
    )


def main(arguments: list[str] | None = None) -> None:
    arguments = sys.argv[1:] if arguments is None else arguments
    if not arguments or arguments[0] in ("-h", "--help"):
        print(usage())
        return
    name, *rest = arguments
    if name == "--version":
        print(__version__)
        return
    if name not in COMMANDS:
        sys.exit(f"unknown command: {name}\n\n{usage()}")
    try:
        importlib.import_module(f"kv_retention.{COMMANDS[name][0]}").main(rest)
    except ModuleNotFoundError as error:
        if error.name not in ("torch", "accelerate", "tvm_ffi"):
            raise
        sys.exit(f"{error.name} is not installed. Run: uv sync --extra gpu")
