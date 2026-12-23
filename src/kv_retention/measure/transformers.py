"""Measure all steps of a recorded run in transformers, with shared noise. This checks the
measurement in AKV, and gives the states of single draws and the location."""

import logging
import platform
import time
from pathlib import Path

import torch
import transformers

from kv_retention.measure.replay import replay_step
from kv_retention.measure.steps import (
    ANALYSES,
    Answers,
    control_random,
    describe_step,
    output_limit,
    step_conditions,
    tool_labels,
)
from kv_retention.models import Model
from kv_retention.serving.memory import kv_bytes_per_token
from kv_retention.trajectories.store import (
    load_trajectory,
    start_results,
    trajectory_directories,
    write_json,
)

log = logging.getLogger(__name__)


def measure_run(
    run: Path,
    out: Path,
    model,
    tokenizer,
    settings: Model,
    answers: Answers,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 10_000,
    context_limit: int = 131_072,
    shard: tuple[int, int] = (0, 1),
    analyses: tuple[str, ...] = ANALYSES,
) -> None:
    run = run.resolve()
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    text_config = model.config.get_text_config()
    config = {
        "run": str(run),
        "model": model.config._name_or_path,
        "dtype": str(model.dtype),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else model.device.type,
        "answers": answers is not None,
        "draws": draws,
        "seed": seed,
        "max_tokens": max_tokens,
        "context_limit": context_limit,
        "analyses": sorted(analyses),
        "kv_bytes_per_token": kv_bytes_per_token(text_config),
        "versions": versions | {"python": platform.python_version()},
    }
    start_results(out, config)
    layer_types = getattr(text_config, "layer_types", None)
    layer_types = layer_types or ["full_attention"] * text_config.num_hidden_layers
    directories = trajectory_directories(run)[shard[0] :: shard[1]]
    for number, directory in enumerate(directories):
        trajectory = load_trajectory(directory)
        for index, call in enumerate(trajectory.steps):
            path = out / directory.name / f"{index:04d}.json"
            if path.exists():
                continue
            name = f"{run.name}/{directory.name}/{call.index}"
            random = control_random(seed, name)
            started = time.time()
            result = replay_step(
                model,
                tokenizer,
                call,
                step=name,
                draws=draws,
                settings=settings,
                answers=answers,
                max_tokens=output_limit(call, max_tokens, context_limit),
                seed=seed,
                conditions=step_conditions(call, random, layer_types, analyses),
            )
            step = describe_step(trajectory, index, tokenizer, settings, answers)
            step["seconds"] = round(time.time() - started, 2)
            step["conditions"] = {
                condition: {
                    "agreement": result.agreement[condition],
                    "token_agreement": result.token_agreement[condition],
                    "tools": [tool_labels(action) for action in actions],
                    "actions": [[action.kind, *action.content] for action in actions],
                    "lengths": [len(output) for output in result.outputs[condition]],
                }
                for condition, actions in result.actions.items()
            }
            path.parent.mkdir(exist_ok=True)
            write_json(path, step)
        log.info("%d/%d %s", number + 1, len(directories), directory.name)
