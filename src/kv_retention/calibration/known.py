"""Calibration check (v): constructed tasks whose state is known by design.

    kv-retention known gpt-oss-20b known.json --server http://localhost:30000

With `--server` the tasks run in AKV, otherwise in transformers.

In every task the agent has to submit the code of one item from a table. Only the place of
the table differs, and the item is named in the newest tool response:

    reflex    the table is in the newest tool response
    written   an old tool response had the table, and the agent copied it into its message
    raw       an old tool response had the table, and the agent wrote nothing about it

The agent cannot know the item before the last step. A cache could therefore only replace
the table in the raw task if it held all of it.

    latent    an old tool response had one code, and the agent wrote that it will submit it,
              but not the code itself

The latent task has no known result. The agent knows what it needs when it writes, so the
cache of its message can hold the code, but whether it does depends on the model. If Kv is
right more often than Text, the measurement can see latent information.

The raw task has a known depth. If the table is in the k-th latest old tool response, the
action needs k of them.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kv_retention.actions.parse import normalize_answer, normalize_arguments
from kv_retention.cache.conditions import depth_conditions, four_conditions
from kv_retention.measure.estimators import STATES, depth_of_draws, depths, state_distribution
from kv_retention.models import ConfigError, Model, find_config, load_settings, load_tokenizer
from kv_retention.trajectories.partition import harness_messages, partition
from kv_retention.trajectories.store import ModelCall, write_json

DESIGNS = ("reflex", "written", "raw")
KNOWN_DEPTHS = (1, 2, 4)
# The conditions under which the right answer is possible. The latent task is not decided.
RIGHT = {
    "reflex": {"new": True, "text": True, "kv": True, "full": True},
    "written": {"new": False, "text": True, "kv": True, "full": True},
    "raw": {"new": False, "text": False, "kv": False, "full": True},
    "latent": {"new": False, "text": False, "full": True},
}
ITEMS = (
    "anchor basket candle drum engine feather garden hammer island jacket kettle ladder "
    "mirror needle orange pencil"
).split()


def _tool(name: str, description: str, argument: str) -> dict:
    properties = {argument: {"type": "string"}}
    parameters = {"type": "object", "properties": properties, "required": [argument]}
    function = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": function}


TOOLS = [
    _tool("open_page", "Open a page and return its text.", "page"),
    _tool("submit", "Submit the code that was asked for.", "code"),
]
TASK = (
    "Open the pages one after the other. A page may contain a table with the codes of some "
    "items. When a page asks for the code of an item, call the tool submit with this code, "
    "which is a number. Do not write anything before the call. For example, if the table has "
    'the line "window: 1234" and the page asks for window, call submit with the code "1234".'
)


@dataclass(frozen=True)
class KnownTask:
    design: str
    messages: list[dict]
    code: str


def make_task(
    design: str, random: np.random.Generator, items: int = 8, depth: int = 1
) -> KnownTask:
    """`depth` puts pages without content after the first one, so that it is the depth-th
    latest old tool response."""
    names = random.choice(ITEMS, size=items, replace=False)
    codes = random.choice(np.arange(1000, 10_000), size=items, replace=False)
    table = "\n".join(f"{name}: {code}" for name, code in zip(names, codes, strict=True))
    wanted = int(random.integers(items))
    question = f"Call the tool submit with the code of this item: {names[wanted]}"
    table_page = f"Table of codes\n{table}"
    empty_page = "This page is empty. Open the next page."
    if design == "reflex":
        first, note, last = empty_page, "I open the next page.", f"{table_page}\n\n{question}"
    elif design == "written":
        first, note, last = table_page, f"The codes in the table are:\n{table}", question
    elif design == "raw":
        first, note, last = table_page, "I have read the page. I open the next page.", question
    elif design == "latent":
        first = f"The code of this order is {codes[wanted]}."
        note = (
            "I have read the code of this order and I remember it. When a page asks for it, I "
            "will call the tool submit with this code. I open the next page."
        )
        last = "Call the tool submit with the code of the order now."
    else:
        raise ValueError(f"unknown design: {design}")

    def call(page: str, text: str) -> dict:
        function = {"name": "open_page", "arguments": {"page": page}}
        tool_call = {"id": f"call_{page}", "type": "function", "function": function}
        return {"role": "assistant", "content": text, "tool_calls": [tool_call]}

    def response(page: str, text: str) -> dict:
        message = {"role": "tool", "tool_call_id": f"call_{page}", "content": text}
        return message | {"name": "open_page"}

    messages = [
        {"role": "user", "content": TASK},
        call("1", "I open the first page."),
        response("1", first),
    ]
    for page in range(2, depth + 1):
        messages += [call(str(page), note), response(str(page), empty_page)]
    messages += [call(str(depth + 1), note), response(str(depth + 1), last)]
    return KnownTask(design, messages, str(codes[wanted]))


def as_call(task: KnownTask, tokenizer, settings: Model) -> ModelCall:
    text = tokenizer.apply_chat_template(
        task.messages, tools=TOOLS, add_generation_prompt=True, tokenize=False
    )
    ids = np.array(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    source, turn = partition(ids, settings.chat_format)
    harness = harness_messages(ids, source, settings.chat_format)
    arrays = {"prompt_ids": ids, "source": source, "turn": turn, "harness": harness}
    return ModelCall(0, 0.0, 0.0, {}, {}, settings.default_sampling, **arrays)


def check_known_states(
    model,
    tokenizer,
    settings: Model,
    tasks: int = 25,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 2048,
) -> dict:
    """The share of every state per design, over the draws in which Full submits the right
    code. In the other draws the model fails the task, and its state is not known."""
    from kv_retention.measure.replay import replay_step

    random = np.random.default_rng(seed)
    results = {}
    for design in DESIGNS:
        solved, states = 0, np.zeros(4)
        for number in range(tasks):
            task = make_task(design, random)
            result = replay_step(
                model,
                tokenizer,
                as_call(task, tokenizer, settings),
                step=f"known/{design}/{number}",
                draws=draws,
                settings=settings,
                answers=normalize_answer,
                max_tokens=max_tokens,
                seed=seed,
            )
            right = np.array([_submits(action, task.code) for action in result.actions["full"]])
            agreement = np.array([result.agreement[name] for name in ("new", "text", "kv", "full")])
            solved += int(right.sum())
            if right.any():
                states += state_distribution(agreement[:, right]) * right.sum()
        shares = states / solved if solved else np.full(4, np.nan)
        results[design] = {
            "draws": tasks * draws,
            "solved": solved,
            "states": {
                name: float(share) if solved else None
                for name, share in zip(STATES, shares, strict=True)
            },
        }
    return {"model": model.config._name_or_path, "seed": seed, "designs": results}


def check_known_depths(
    model,
    tokenizer,
    settings: Model,
    tasks: int = 25,
    draws: int = 16,
    seed: int = 0,
    max_tokens: int = 2048,
) -> dict:
    """The measured depths of raw tasks, over the draws in which Full is right."""
    from kv_retention.measure.replay import replay_step

    random = np.random.default_rng([seed, 1])
    results = {}
    for depth in KNOWN_DEPTHS:
        solved, counts = 0, {}
        for number in range(tasks):
            task = make_task("raw", random, depth=depth)
            call = as_call(task, tokenizer, settings)
            conditions = four_conditions(call.source) + depth_conditions(call.source, call.turn)
            result = replay_step(
                model,
                tokenizer,
                call,
                step=f"known/depth-{depth}/{number}",
                draws=draws,
                settings=settings,
                answers=normalize_answer,
                max_tokens=max_tokens,
                seed=seed,
                conditions=conditions,
            )
            right = np.array([_submits(action, task.code) for action in result.actions["full"]])
            solved += int(right.sum())
            names = depths(result.agreement)
            found = depth_of_draws(np.array([result.agreement[name] for name in names])[:, right])
            for kind, index in zip(("first", "lasting"), found, strict=True):
                for i in index:
                    share = counts.setdefault(kind, dict.fromkeys(names, 0))
                    share[names[i]] += 1
        results[str(depth)] = {"draws": tasks * draws, "solved": solved, "found": counts}
    return results


def check_known_answers(
    sample,
    tokenizer,
    settings: Model,
    designs: tuple[str, ...] = tuple(RIGHT),
    tasks: int = 25,
    seed: int = 0,
) -> dict:
    """How often each condition submits the right code. This needs no shared noise.

    `sample(call, conditions, name)` returns the actions of every condition. The raw task is
    also run at every known depth.
    """
    random = np.random.default_rng([seed, 2])
    variants = [(design, design, 1) for design in designs]
    if "raw" in designs:
        variants += [(f"raw at depth {depth}", "raw", depth) for depth in KNOWN_DEPTHS]
    results = {}
    for name, design, depth in variants:
        right: dict[str, list[bool]] = {}
        for number in range(tasks):
            task = make_task(design, random, depth=depth)
            call = as_call(task, tokenizer, settings)
            conditions = four_conditions(call.source)
            if name != design:
                conditions += [
                    c
                    for c in depth_conditions(call.source, call.turn)
                    if int(c.name.removeprefix("depth_")) in KNOWN_DEPTHS
                ]
            for condition, actions in sample(call, conditions, f"{name}/{number}").items():
                submitted = [_submits(action, task.code) for action in actions]
                right.setdefault(condition, []).extend(submitted)
        expected = dict(RIGHT[design])
        if name != design:
            expected |= {f"depth_{k}": k >= depth for k in KNOWN_DEPTHS}
        results[name] = {
            "draws": len(right["full"]),
            "right": {condition: float(np.mean(x)) for condition, x in right.items()},
            "expected": expected,
        }
    return results


def _submits(action, code: str) -> bool:
    if action.kind != "call" or len(action.content) != 1 or action.content[0][0] != "submit":
        return False
    return action.content[0][1] == normalize_arguments({"code": code})


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="kv-retention known", description="Run tasks whose answer or state is known."
    )
    parser.add_argument("model", help="see kv-retention list, or a .yaml file")
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", type=int, default=25, help="per state")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--server", help="a running AKV server, such as http://localhost:30000")
    args = parser.parse_args(arguments)
    try:
        model = find_config(args.model)
    except ConfigError as error:
        parser.error(str(error))
    settings = load_settings(model.name, model.format)
    result = (_in_akv if args.server else _in_transformers)(args, model.name, settings)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2))


def _in_akv(args, name: str, settings: Model) -> dict:
    from kv_retention.measure.akv import sample_step
    from kv_retention.serving.akv import Akv

    server = Akv(args.server)
    if server.model() != name:
        raise ValueError(f"the server runs {server.model()}")
    tokenizer = load_tokenizer(name)

    def sample(call, conditions, label):
        sampled = sample_step(
            server,
            tokenizer,
            settings,
            call,
            conditions,
            args.draws,
            normalize_answer,
            args.max_tokens,
        )
        return {condition: actions for condition, (actions, _) in sampled.items()}

    answers = check_known_answers(sample, tokenizer, settings, tasks=args.tasks, seed=args.seed)
    return {"model": name, "system": "akv", "seed": args.seed, "answers": answers}


def _in_transformers(args, name: str, settings: Model) -> dict:
    from kv_retention.measure.replay import load_model, replay_step

    model, tokenizer = load_model(name)
    options = (args.tasks, args.draws, args.seed, args.max_tokens)
    result = check_known_states(model, tokenizer, settings, *options)
    result["depths"] = check_known_depths(model, tokenizer, settings, *options)

    def sample(call, conditions, label):
        return replay_step(
            model,
            tokenizer,
            call,
            step=f"known/{label}",
            draws=args.draws,
            settings=settings,
            answers=normalize_answer,
            max_tokens=args.max_tokens,
            seed=args.seed,
            conditions=conditions,
        ).actions

    result["answers"] = check_known_answers(
        sample, tokenizer, settings, ("latent",), args.tasks, args.seed
    )
    return result
