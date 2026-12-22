"""Replay all steps of a recorded run and store one result per step.

    uv run --extra gpu python -m kv_retention.measure.run data/trajectories/RUN data/results/RUN

A run that was interrupted continues where it stopped. `--shard 0/4` to `--shard 3/4`
divide the trajectories among four processes that write to the same directory.
`--analyses` without a value measures the states only, which costs much less.
"""

import argparse
import hashlib
import json
import logging
import platform
import re
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from kv_retention.actions.parse import Action, parse_action
from kv_retention.cache.conditions import (
    DEPTHS,
    Condition,
    depth_conditions,
    four_conditions,
    latest_tool_responses,
    mixed_conditions,
    rolling_conditions,
)
from kv_retention.calibration.controls import control_conditions
from kv_retention.measure.replay import load_model, replay_step
from kv_retention.serving.memory import kv_bytes_per_token
from kv_retention.trajectories.models import MODELS, Model
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import (
    ModelCall,
    Trajectory,
    load_trajectory,
    trajectory_directories,
    write_json,
)

log = logging.getLogger(__name__)

ANALYSES = ("depth", "rolling", "mixed")


def tool_label(action: Action) -> str:
    """The tool of an action. For a shell, also the program that is run: every action of
    mini-swe-agent is a call of `bash`, so the name of the tool alone says nothing."""
    if action.kind != "call":
        return action.kind
    return _call_label(*action.content[0])


def tool_labels(action: Action) -> str:
    """The same for all calls of an action. Two actions with equal labels use the same
    tools, possibly with other arguments."""
    if action.kind != "call":
        return action.kind
    return " + ".join(_call_label(*call) for call in action.content)


def _call_label(name: str, arguments: str) -> str:
    try:
        command = json.loads(arguments)["command"]
        # Leading changes of the directory and assignments are not the program.
        command = re.sub(r"^(\s*(cd\s+[^&;\n]*(&&|;|\n)|\w+=\S*\s))*\s*", "", command)
        return f"{name}:{Path(command.split()[0]).name}"
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return name


def step_conditions(call: ModelCall, random, layer_types: list[str], analyses) -> list[Condition]:
    """Everything that is measured at one step. Depth and location are about old tool
    responses, so a step without any has the four conditions and their controls only."""
    source, turn = call.source, call.turn
    conditions = four_conditions(source) + control_conditions(source, random)
    if (source == Source.OLD_TOOL).any():
        if "depth" in analyses:
            conditions += depth_conditions(source, turn)
        if "rolling" in analyses:
            conditions += rolling_conditions(source, turn)
        if "mixed" in analyses:
            conditions += mixed_conditions(source, layer_types)
    return conditions


def control_random(seed: int, name: str) -> np.random.Generator:
    """The source of the random control of one step."""
    digest = hashlib.sha256(f"control/{seed}/{name}".encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:16], "big"))


def output_limit(call: ModelCall, max_tokens: int, context_limit: int) -> int:
    limit = call.sampling.get("max_tokens") or call.sampling.get("max_completion_tokens")
    limit = min(limit or max_tokens, max_tokens, context_limit - len(call.prompt_ids))
    if limit < 1:
        raise ValueError(f"call {call.index}: the prompt is longer than the context limit")
    return limit


def describe_step(
    trajectory: Trajectory, index: int, tokenizer, settings: Model, answers: bool
) -> dict:
    """What the results are broken down by."""

    def recorded(call: ModelCall) -> str:
        finished = len(call.output_ids) > 0 and int(call.output_ids[-1]) in settings.stop_ids
        text = tokenizer.decode(call.output_ids)
        return tool_label(parse_action(text, finished, answers, settings.thinks))

    call = trajectory.steps[index]
    counts = [int((call.source == value).sum()) for value in Source]
    newest = call.source == Source.NEW_TOOL
    return {
        "task": trajectory.task_id,
        "step": index,
        "call": call.index,
        "tokens": dict(zip("PSON", counts, strict=True)),
        # |O_t^(k)|, the tokens that depth k restores
        "restored": {k: int(latest_tool_responses(call.source, call.turn, k).sum()) for k in DEPTHS}
        | {"full": counts[Source.OLD_TOOL]},
        "tool": recorded(call),
        "answered_tool": recorded(trajectory.steps[index - 1]) if index else None,
        "harness_in_newest": bool(call.harness[newest].any()),
        "harness_tokens_in_old": int(call.harness[call.source == Source.OLD_TOOL].sum()),
    }


def start_results(out: Path, config: dict) -> None:
    """Results of different settings or versions are not mixed in one directory."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "config.json"
    if not path.exists():
        write_json(path, config)
    stored = json.loads(path.read_text())
    different = sorted(k for k in stored | config if stored.get(k) != config.get(k))
    if different:
        raise ValueError(f"{out} has results with other settings: {', '.join(different)}")


def measure_run(
    run: Path,
    out: Path,
    model,
    tokenizer,
    settings: Model,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 10_000,
    context_limit: int = 131_072,
    shard: tuple[int, int] = (0, 1),
    analyses: tuple[str, ...] = ANALYSES,
) -> None:
    run = run.resolve()
    answers = not run.name.startswith("swebench")
    versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    text_config = model.config.get_text_config()
    config = {
        "run": str(run),
        "model": model.config._name_or_path,
        "dtype": str(model.dtype),
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else model.device.type,
        "answers": answers,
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
                stop_ids=settings.stop_ids,
                answers=answers,
                max_tokens=output_limit(call, max_tokens, context_limit),
                seed=seed,
                conditions=step_conditions(call, random, layer_types, analyses),
                thinks=settings.thinks,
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay all steps of a recorded run.")
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=10_000)
    parser.add_argument("--shard", default="0/1", help="INDEX/COUNT")
    parser.add_argument("--analyses", nargs="*", choices=ANALYSES, default=ANALYSES)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    index, count = (int(x) for x in args.shard.split("/"))
    if not 0 <= index < count:
        parser.error("the shard must be INDEX/COUNT with INDEX < COUNT")
    directories = trajectory_directories(args.run)
    name = load_trajectory(directories[0]).steps[0].request["model"]
    model, tokenizer = load_model(name)
    measure_run(
        args.run,
        args.out,
        model,
        tokenizer,
        MODELS[name],
        draws=args.draws,
        seed=args.seed,
        max_tokens=args.max_tokens,
        shard=(index, count),
        analyses=tuple(args.analyses),
    )


if __name__ == "__main__":
    main()
