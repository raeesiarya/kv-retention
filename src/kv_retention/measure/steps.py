"""What is measured at a step, and how it is described. Needs numpy only."""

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
    rolling_conditions,
)
from kv_retention.calibration.controls import control_conditions
from kv_retention.models import Model
from kv_retention.trajectories.partition import Source
from kv_retention.trajectories.store import ModelCall, Trajectory

ANALYSES = ("depth", "rolling")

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


def step_conditions(call: ModelCall, random, analyses) -> list[Condition]:
    """Everything that is measured at one step. Depth and the rolling cache are about old
    tool responses, so a step without any has the four conditions and their controls only."""
    source, turn = call.source, call.turn
    conditions = four_conditions(source) + control_conditions(source, random)
    if (source == Source.OLD_TOOL).any():
        if "depth" in analyses:
            conditions += depth_conditions(source, turn)
        if "rolling" in analyses:
            conditions += rolling_conditions(source, turn)
    return conditions


def positive(value: str) -> int:
    """The type of an option."""
    if int(value) < 1:
        raise ValueError
    return int(value)


def chosen_steps(trajectory: Trajectory, count: int | None, seed: int) -> list[int]:
    """Which steps of a task are measured: all, or `count` random ones that have old tool
    responses, since the others say nothing about them. A larger count adds steps to those of
    a smaller one."""
    if count is None:
        return list(range(len(trajectory.steps)))
    useful = [i for i, c in enumerate(trajectory.steps) if (c.source == Source.OLD_TOOL).any()]
    digest = hashlib.sha256(f"steps/{seed}/{trajectory.task_id}".encode()).digest()
    random = np.random.default_rng(int.from_bytes(digest[:16], "big"))
    return sorted(int(i) for i in random.permutation(useful)[:count])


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


def _words(text: str) -> set[str]:
    """Names, numbers and other words of at least three characters. gpt-oss shows tool
    responses as JSON, in which line breaks and some letters are escaped."""
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda found: chr(int(found.group(1), 16)), text)
    text = re.sub(r"\\+[nrt]", " ", text)
    return set(re.findall(r"\w{3,}", text.casefold()))


def _words_of(call: ModelCall, mask: np.ndarray, tokenizer) -> set[str]:
    """The words of the tokens in a mask, without joining parts that are not neighbours."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    parts = (tokenizer.decode(call.prompt_ids[a:b]) for a, b in edges.reshape(-1, 2))
    return _words(" ".join(parts))


def only_in_old(call: ModelCall, action: Action, tokenizer) -> list[str]:
    """The words of an action that an old tool response has, and that are nowhere in what
    the step sees under Text and Kv. Without the old responses, the agent can know such a
    detail only from the cache of its own messages."""
    old = call.source == Source.OLD_TOOL
    used = _words(" ".join(part if isinstance(part, str) else part[1] for part in action.content))
    if not used or not old.any():
        return []
    hidden = _words_of(call, old, tokenizer) - _words_of(call, ~old, tokenizer)
    return sorted(used & hidden)


def describe_step(
    trajectory: Trajectory, index: int, tokenizer, settings: Model, answers: Answers
) -> dict:
    """What the results are broken down by."""

    def recorded(call: ModelCall) -> Action:
        finished = len(call.output_ids) > 0 and int(call.output_ids[-1]) in settings.stop_ids
        text = tokenizer.decode(call.output_ids)
        return parse_action(text, finished, settings.chat_format, answers)

    call = trajectory.steps[index]
    action = recorded(call)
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
        "tool": tool_label(action),
        # From the recorded action, which none of the measured draws depends on
        "only_in_old": only_in_old(call, action, tokenizer),
        "answered_tool": tool_label(recorded(trajectory.steps[index - 1])) if index else None,
        "harness_in_newest": bool(call.harness[newest].any()),
        "harness_tokens_in_old": int(call.harness[call.source == Source.OLD_TOOL].sum()),
    }
