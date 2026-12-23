"""Measure all steps of recorded trajectories.

    kv-retention serve akv gpt-oss-20b
    kv-retention measure data/runs/NAME/trajectories/RUN data/runs/NAME/results/RUN

An interrupted measurement continues where it stopped. In transformers, `--shard 0/4` to
`--shard 3/4` divide the trajectories among four processes that write to the same directory.
`--analyses` without a value measures the four conditions and their controls only.
"""

import argparse
import logging
from pathlib import Path

from kv_retention.measure.steps import AKV_ANALYSES, ANALYSES
from kv_retention.serving.serve import CONTEXT_LENGTH
from kv_retention.trajectories.recording import read_recording


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kv-retention measure", description="Measure all steps of recorded trajectories."
    )
    add = parser.add_argument
    add("run", type=Path, help="directory of the trajectories")
    add("out", type=Path, help="directory for the results")
    add("--system", choices=("akv", "transformers"), default="akv")
    add("--draws", type=int, default=16, help="per condition")
    add("--seed", type=int, default=0)
    add("--max-tokens", type=int, default=10_000, help="of one output")
    add("--context-length", type=int, default=CONTEXT_LENGTH)
    add("--analyses", nargs="*", choices=ANALYSES, help="default: all that the system can do")
    add("--server", default="http://localhost:30000", help="of AKV")
    add("--workers", type=int, default=4, help="steps at the same time, in AKV")
    add("--shard", default="0/1", help="INDEX/COUNT, in transformers")
    args = parser.parse_args(arguments)
    possible = AKV_ANALYSES if args.system == "akv" else ANALYSES
    analyses = possible if args.analyses is None else tuple(args.analyses)
    if set(analyses) - set(possible):
        parser.error("AKV cannot mix two caches, so mixed needs --system transformers")
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count:
        parser.error("the shard must be INDEX/COUNT with INDEX < COUNT")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    recording = read_recording(args.run)
    options = {
        "draws": args.draws,
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "context_limit": args.context_length,
        "analyses": analyses,
    }
    if args.system == "akv":
        from kv_retention.measure import akv
        from kv_retention.models import load_tokenizer
        from kv_retention.serving.akv import Akv

        akv.measure_run(
            args.run,
            args.out,
            Akv(args.server),
            load_tokenizer(recording.model),
            recording.model,
            recording.settings(),
            recording.answers,
            workers=args.workers,
            **options,
        )
    else:
        from kv_retention.measure import transformers
        from kv_retention.measure.replay import load_model

        model, tokenizer = load_model(recording.model)
        transformers.measure_run(
            args.run,
            args.out,
            model,
            tokenizer,
            recording.settings(),
            recording.answers,
            shard=(index, count),
            **options,
        )
