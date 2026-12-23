"""Measure all steps of recorded trajectories.

    kv-retention serve akv gpt-oss-20b
    kv-retention measure data/runs/NAME/trajectories/RUN data/runs/NAME/results/RUN

An interrupted measurement continues where it stopped. `--analyses` without a value measures
the four conditions and their controls only.
"""

import argparse
import logging
from pathlib import Path

from kv_retention.measure import akv
from kv_retention.measure.steps import ANALYSES, positive
from kv_retention.models import load_tokenizer
from kv_retention.serving.akv import Akv
from kv_retention.serving.serve import CONTEXT_LENGTH
from kv_retention.trajectories.recording import read_recording


def main(arguments: list[str] | None = None) -> None:
    """Measure a recorded run with the server at `--server`.

    Args:
        arguments: The options. Those of the process if None.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention measure", description="Measure all steps of recorded trajectories."
    )
    add = parser.add_argument
    add("run", type=Path, help="directory of the trajectories")
    add("out", type=Path, help="directory for the results")
    add("--draws", type=int, default=16, help="per condition")
    add("--seed", type=int, default=0, help="of the random control and the chosen steps")
    add("--steps-per-task", type=positive, help="random steps of every task (default: all)")
    add("--max-tokens", type=int, default=10_000, help="of one output")
    add("--context-length", type=int, default=CONTEXT_LENGTH)
    add("--analyses", nargs="*", choices=ANALYSES, default=list(ANALYSES))
    add("--server", default="http://localhost:30000", help="of AKV")
    add("--workers", type=int, default=4, help="steps at the same time")
    args = parser.parse_args(arguments)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    recording = read_recording(args.run)
    akv.measure_run(
        args.run,
        args.out,
        Akv(args.server),
        load_tokenizer(recording.model),
        recording.model,
        recording.settings(),
        recording.answers,
        draws=args.draws,
        seed=args.seed,
        max_tokens=args.max_tokens,
        context_limit=args.context_length,
        analyses=tuple(args.analyses),
        workers=args.workers,
        steps_per_task=args.steps_per_task,
    )
