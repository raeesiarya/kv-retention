"""What is measured at a step, and how it is described. The same for AKV and transformers, and
needs numpy only."""

import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np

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
from kv_retention.models import Model
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import ModelCall, Trajectory

ANALYSES = ("depth", "rolling", "mixed")
AKV_ANALYSES = ("depth", "rolling")  # AKV cannot mix two caches

# How a benchmark normalizes an answer in plain text, see Benchmark.answers
Answers = Callable[[str], str] | None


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
    trajectory: Trajectory, index: int, tokenizer, settings: Model, answers: Answers
) -> dict:
    """What the results are broken down by."""

    def recorded(call: ModelCall) -> str:
        finished = len(call.output_ids) > 0 and int(call.output_ids[-1]) in settings.stop_ids
        text = tokenizer.decode(call.output_ids)
        return tool_label(parse_action(text, finished, settings.chat_format, answers))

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
