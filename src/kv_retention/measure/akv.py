"""Measure all steps of a recorded run in AKV. This is the main measurement.

    scripts/serve_akv.sh openai/gpt-oss-20b
    uv run --extra gpu python -m kv_retention.measure.akv data/trajectories/RUN data/results/RUN

Every condition gets independent draws from an unmodified server, and the results are
distributions of the action. The states of single draws need shared noise and exist only in
the replay with transformers (kv_retention.measure.run), which checks this measurement.

A run that was interrupted continues where it stopped.
"""

import argparse
import logging
import platform
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from kv_retention.actions.parse import Action, parse_action
from kv_retention.cache.conditions import Condition
from kv_retention.measure.run import (
    control_random,
    describe_step,
    output_limit,
    start_results,
    step_conditions,
    tool_labels,
)
from kv_retention.serving.akv import (
    NEVER,
    SOURCE,
    Akv,
    compile_program,
    make_request,
    sampling_params,
)
from kv_retention.trajectories.models import MODELS, Model
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import (
    ModelCall,
    load_trajectory,
    trajectory_directories,
    write_json,
)

log = logging.getLogger(__name__)

ANALYSES = ("depth", "rolling")  # AKV cannot mix two caches


def sample_step(
    server: Akv,
    tokenizer,
    settings: Model,
    call: ModelCall,
    conditions: list[Condition],
    draws: int,
    answers: bool,
    max_tokens: int,
) -> dict[str, tuple[list[Action], list[int]]]:
    """The actions and the lengths of `draws` outputs per condition. Conditions that are the
    same computation at this step share their outputs."""
    newest = call.source == Source.NEW_TOOL
    params = sampling_params(call.sampling, settings.stop_ids, max_tokens, draws)
    done: dict[tuple, tuple[list[Action], list[int]]] = {}
    for condition in conditions:
        if condition.key in done:
            continue
        outputs = server.generate(make_request(call.prompt_ids, newest, condition), params)
        actions = [
            parse_action(tokenizer.decode(o.ids), o.finished, answers, settings.thinks)
            for o in outputs
        ]
        done[condition.key] = actions, [len(o.ids) for o in outputs]
    return {condition.name: done[condition.key] for condition in conditions}


def _akv_version() -> str:
    command = ["git", "-C", str(SOURCE), "rev-parse", "HEAD"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() or "unknown"


def measure_run(
    run: Path,
    out: Path,
    server: Akv,
    tokenizer,
    name: str,
    settings: Model,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 10_000,
    context_limit: int = 131_072,
    analyses: tuple[str, ...] = ANALYSES,
    workers: int = 4,
) -> None:
    """`workers` steps are measured at the same time. The server batches their requests."""
    if draws < 2:
        raise ValueError("a distribution needs at least 2 draws")
    if server.model() != name:
        raise ValueError(f"the server runs {server.model()}, the run was recorded with {name}")
    run = run.resolve()
    answers = not run.name.startswith("swebench")
    config = {
        "run": str(run),
        "model": name,
        "system": "akv",
        "answers": answers,
        "draws": draws,
        "seed": seed,  # of the random control. The server draws its own noise.
        "max_tokens": max_tokens,
        "context_limit": context_limit,
        "analyses": sorted(analyses),
        "versions": {"akv": _akv_version(), "python": platform.python_version()},
    }
    start_results(out, config)
    # Builds the compiler once, before the threads need it.
    compile_program(np.array([0]), np.array([NEVER]))

    def measure(trajectory, index: int, path: Path) -> None:
        call = trajectory.steps[index]
        random = control_random(seed, f"{run.name}/{trajectory.task_id}/{call.index}")
        started = time.time()
        sampled = sample_step(
            server,
            tokenizer,
            settings,
            call,
            step_conditions(call, random, [], analyses),
            draws,
            answers,
            output_limit(call, max_tokens, context_limit),
        )
        step = describe_step(trajectory, index, tokenizer, settings, answers)
        step["seconds"] = round(time.time() - started, 2)
        step["conditions"] = {
            condition: {
                "tools": [tool_labels(action) for action in actions],
                "actions": [[action.kind, *action.content] for action in actions],
                "lengths": lengths,
            }
            for condition, (actions, lengths) in sampled.items()
        }
        path.parent.mkdir(exist_ok=True)
        write_json(path, step)

    with ThreadPoolExecutor(workers) as pool:
        waiting = []
        for directory in trajectory_directories(run):
            trajectory = load_trajectory(directory)
            for index in range(len(trajectory.steps)):
                path = out / directory.name / f"{index:04d}.json"
                if not path.exists():
                    waiting.append(pool.submit(measure, trajectory, index, path))
        try:
            for number, finished in enumerate(as_completed(waiting)):
                finished.result()
                log.info("%d/%d steps", number + 1, len(waiting))
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure all steps of a run in AKV.")
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--server", default="http://localhost:30000")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument("--workers", type=int, default=4, help="steps at the same time")
    parser.add_argument("--analyses", nargs="*", choices=ANALYSES, default=ANALYSES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    from transformers import AutoTokenizer

    directories = trajectory_directories(args.run)
    name = load_trajectory(directories[0]).steps[0].request["model"]
    measure_run(
        args.run,
        args.out,
        Akv(args.server),
        AutoTokenizer.from_pretrained(name),
        name,
        MODELS[name],
        draws=args.draws,
        seed=args.seed,
        max_tokens=args.max_tokens,
        analyses=tuple(args.analyses),
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
