"""Measure all steps of a recorded run in AKV.

Every condition gets independent draws from an unmodified server, and the results are
distributions of the action.

A run that was interrupted continues where it stopped.
"""

import os
import platform
import subprocess
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from kv_retention.actions.parse import Action, parse_action
from kv_retention.cache.conditions import Condition
from kv_retention.measure.steps import (
    ANALYSES,
    Answers,
    chosen_steps,
    control_random,
    describe_step,
    output_limit,
    step_conditions,
    tool_labels,
)
from kv_retention.models import Model
from kv_retention.progress import bar
from kv_retention.serving.akv import (
    NEVER,
    SOURCE,
    Akv,
    Output,
    compile_program,
    make_request,
    sampling_params,
)
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import (
    ModelCall,
    load_trajectory,
    save_outputs,
    start_results,
    trajectory_directories,
    write_json,
)


def sample_step(
    server: Akv,
    tokenizer,
    settings: Model,
    call: ModelCall,
    conditions: list[Condition],
    draws: int,
    answers: Answers,
    max_tokens: int,
    progress: Callable[[], None] = lambda: None,
) -> dict[str, tuple[list[Action], list[Output]]]:
    """Draw outputs for one step under every condition.

    Conditions that are the same computation at this step share their outputs.

    Args:
        server: The client of a running AKV.
        tokenizer: The tokenizer of the model.
        settings: The settings of the model.
        call: The recorded step.
        conditions: The conditions to measure.
        draws: The number of independent outputs per condition.
        answers: Normalizes an answer in plain text, see `Benchmark.answers`.
        max_tokens: The limit of one output.
        progress: Called after every condition that was computed.

    Returns:
        The actions and the outputs of every condition, by its name.
    """
    newest = call.source == Source.NEW_TOOL
    params = sampling_params(call.sampling, settings.stop_ids, max_tokens, draws)
    done: dict[tuple, tuple[list[Action], list[Output]]] = {}
    for condition in conditions:
        if condition.key in done:
            continue
        outputs = server.generate(make_request(call.prompt_ids, newest, condition), params)
        actions = [
            parse_action(tokenizer.decode(o.ids), o.finished, settings.chat_format, answers)
            for o in outputs
        ]
        done[condition.key] = actions, outputs
        progress()
    return {condition.name: done[condition.key] for condition in conditions}


def _akv_version() -> str:
    """Read the commit of the submodule with AKV.

    Returns:
        The hash of the commit, or "unknown".
    """
    command = ["git", "-C", str(SOURCE), "rev-parse", "HEAD"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip() or "unknown"


def measure_run(
    run: Path,
    out: Path,
    server: Akv,
    tokenizer,
    name: str,
    settings: Model,
    answers: Answers,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 10_000,
    context_limit: int = 131_072,
    analyses: tuple[str, ...] = ANALYSES,
    workers: int = 4,
    steps_per_task: int | None = None,
) -> None:
    """Measure the steps of a recorded run, and write one file per step.

    Args:
        run: Directory of the trajectories.
        out: Directory of the results. Steps that it already has are skipped.
        server: The client of a running AKV.
        tokenizer: The tokenizer of the model.
        name: The model that the run was recorded with, on Hugging Face.
        settings: The settings of the model.
        answers: Normalizes an answer in plain text, see `Benchmark.answers`.
        draws: The number of independent outputs per condition.
        seed: The seed of the random control and of the chosen steps.
        max_tokens: The limit of one output.
        context_limit: The limit of the prompt and the output together.
        analyses: Names from `ANALYSES`.
        workers: Steps that are measured at the same time. The server batches their requests.
        steps_per_task: The number of random steps of every task, or None for all.

    Raises:
        ValueError: If there are fewer than 2 draws, if the server runs another model, or if
            `out` has results with other settings.
    """
    if draws < 2:
        raise ValueError("a distribution needs at least 2 draws")
    if server.model() != name:
        raise ValueError(f"the server runs {server.model()}, the run was recorded with {name}")
    run = run.resolve()
    config = {
        # Relative, so that a run can be copied to another machine
        "run": os.path.relpath(run, out.resolve()),
        "model": name,
        "system": "akv",
        "answers": answers is not None,
        "draws": draws,
        "seed": seed,  # of the control and the chosen steps. The server draws its own noise.
        "max_tokens": max_tokens,
        "context_limit": context_limit,
        "analyses": sorted(analyses),
        "steps_per_task": steps_per_task,
        "versions": {"akv": _akv_version(), "python": platform.python_version()},
    }
    start_results(out, config)
    # Builds the compiler once, before the threads need it.
    compile_program(np.array([0]), np.array([NEVER]))

    def conditions_of(trajectory, index: int) -> list[Condition]:
        """Build the conditions of one step, which are the same every time.

        Args:
            trajectory: The recorded task.
            index: The index of the step.

        Returns:
            The conditions.
        """
        call = trajectory.steps[index]
        random = control_random(seed, f"{run.name}/{trajectory.task_id}/{call.index}")
        return step_conditions(call, random, analyses)

    def condition_done() -> None:
        """Move the progress bar on. The threads take turns."""
        with shown.get_lock():
            shown.update()

    def measure(trajectory, index: int, path: Path) -> None:
        """Measure one step and write its files.

        Args:
            trajectory: The recorded task.
            index: The index of the step.
            path: The JSON file to write.
        """
        call = trajectory.steps[index]
        started = time.time()
        sampled = sample_step(
            server,
            tokenizer,
            settings,
            call,
            conditions_of(trajectory, index),
            draws,
            answers,
            output_limit(call, max_tokens, context_limit),
            condition_done,
        )
        step = describe_step(trajectory, index, tokenizer, settings, answers)
        step["seconds"] = round(time.time() - started, 2)
        step["conditions"] = {
            condition: {
                "tools": [tool_labels(action) for action in actions],
                "actions": [[action.kind, *action.content] for action in actions],
                "lengths": [len(x.ids) for x in outputs],
            }
            for condition, (actions, outputs) in sampled.items()
        }
        path.parent.mkdir(exist_ok=True)
        step["outputs"] = save_outputs(path, {name: x for name, (_, x) in sampled.items()})
        write_json(path, step)  # written last: a step exists once its JSON file does

    steps, total = [], 0
    for directory in bar(trajectory_directories(run), desc="reading", unit="task", leave=False):
        trajectory = load_trajectory(directory)
        for index in chosen_steps(trajectory, steps_per_task, seed):
            path = out / directory.name / f"{index:04d}.json"
            if not path.exists():
                steps.append((trajectory, index, path))
                total += len({condition.key for condition in conditions_of(trajectory, index)})

    # The bar counts conditions, since a single step can take many minutes.
    with (
        bar(total=total, desc="measuring", unit="condition") as shown,
        ThreadPoolExecutor(workers) as pool,
    ):
        shown.set_postfix_str(f"0/{len(steps)} steps")
        waiting = [pool.submit(measure, *step) for step in steps]
        try:
            for number, finished in enumerate(as_completed(waiting)):
                finished.result()
                shown.set_postfix_str(f"{number + 1}/{len(steps)} steps")
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise
