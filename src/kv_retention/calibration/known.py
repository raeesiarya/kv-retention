"""Constructed tasks, for which the design decides which conditions can give the right answer.

    kv-retention serve akv gpt-oss-20b
    kv-retention known gpt-oss-20b known.json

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kv_retention.actions.parse import normalize_answer, normalize_arguments
from kv_retention.cache.conditions import depth_conditions, four_conditions
from kv_retention.measure.akv import sample_step
from kv_retention.measure.steps import positive
from kv_retention.models import ConfigError, Model, find_config, load_tokenizer
from kv_retention.progress import bar
from kv_retention.serving.akv import NEVER, Akv, compile_program
from kv_retention.trajectories.partition import harness_messages, partition
from kv_retention.trajectories.store import ModelCall, write_json

KNOWN_DEPTHS = (1, 4)  # some of DEPTHS
WORKERS = 8  # tasks at the same time, which are short
# The conditions under which the right answer is possible. The latent task is not decided.
RIGHT = {
    "reflex": {"new": True, "text": True, "kv": True, "full": True},
    "written": {"new": False, "text": True, "kv": True, "full": True},
    "raw": {"new": False, "text": False, "kv": False, "full": True},
    "latent": {"new": False, "text": False, "full": True},
}
ITEMS = [
    "anchor",
    "basket",
    "candle",
    "drum",
    "engine",
    "feather",
    "garden",
    "hammer",
    "island",
    "jacket",
    "kettle",
    "ladder",
    "mirror",
    "needle",
    "orange",
    "pencil",
]


def _tool(name: str, description: str, argument: str) -> dict:
    """Describe a tool with one string argument, as in a chat request.

    Args:
        name: The name of the tool.
        description: What the tool does.
        argument: The name of its argument.

    Returns:
        The entry for the list `tools`.
    """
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
    """The messages of a constructed task, and the code that the agent has to submit."""

    design: str
    messages: list[dict]
    code: str


def make_task(
    design: str, random: np.random.Generator, items: int = 8, depth: int = 1
) -> KnownTask:
    """Construct a task at random.

    Args:
        design: A key of `RIGHT`.
        random: Chooses the items, the codes and the item that is asked for.
        items: The number of items in the table.
        depth: Puts pages without content after the first one, so that it is the depth-th latest
            old tool response.

    Returns:
        The task.

    Raises:
        ValueError: If the design is unknown.
    """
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
        """Write a message of the agent that opens a page.

        Args:
            page: The page to open.
            text: What the agent writes before the call.

        Returns:
            The assistant message.
        """
        function = {"name": "open_page", "arguments": {"page": page}}
        tool_call = {"id": f"call_{page}", "type": "function", "function": function}
        return {"role": "assistant", "content": text, "tool_calls": [tool_call]}

    def response(page: str, text: str) -> dict:
        """Write the tool response with the content of a page.

        Args:
            page: The page that was opened.
            text: Its content.

        Returns:
            The tool message.
        """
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
    """Render a task as if it had been recorded.

    Args:
        task: The task.
        tokenizer: The tokenizer of the model, with its chat template.
        settings: The settings of the model.

    Returns:
        A model call with the token ids and their partition, and without an output.
    """
    text = tokenizer.apply_chat_template(
        task.messages, tools=TOOLS, add_generation_prompt=True, tokenize=False
    )
    ids = np.array(tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
    source, turn = partition(ids, settings.chat_format)
    harness = harness_messages(ids, source, settings.chat_format)
    arrays = {"prompt_ids": ids, "source": source, "turn": turn, "harness": harness}
    return ModelCall(0, 0.0, 0.0, {}, {}, settings.default_sampling, **arrays)


def check_known_answers(
    sample,
    tokenizer,
    settings: Model,
    tasks: int = 25,
    seed: int = 0,
    workers: int = 1,
) -> dict:
    """Measure how often each condition submits the right code.

    The raw task is also run at every known depth.

    Args:
        sample: `sample(call, conditions, name)` returns the actions of every condition. It is
            called from several threads if there are several workers.
        tokenizer: The tokenizer of the model.
        settings: The settings of the model.
        tasks: The number of tasks per design.
        seed: The seed of the tasks.
        workers: Tasks that are measured at the same time. The server batches their requests.

    Returns:
        For every design the number of `draws`, the share that is `right` by condition, and
        whether the right answer is `expected`.
    """
    random = np.random.default_rng([seed, 2])
    variants = [(design, design, 1) for design in RIGHT]
    variants += [(f"raw at depth {depth}", "raw", depth) for depth in KNOWN_DEPTHS]
    jobs = []
    for name, design, depth in variants:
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
            jobs.append((name, task, (call, conditions, f"{name}/{number}")))

    right: dict[str, dict[str, list[bool]]] = {name: {} for name, _, _ in variants}
    with (
        bar(total=len(jobs), desc="known tasks", unit="task", leave=False) as shown,
        ThreadPoolExecutor(workers) as pool,
    ):
        running = {pool.submit(sample, *arguments): (name, task) for name, task, arguments in jobs}
        try:
            for finished in as_completed(running):
                name, task = running[finished]
                for condition, actions in finished.result().items():
                    submitted = [_submits(action, task.code) for action in actions]
                    right[name].setdefault(condition, []).extend(submitted)
                shown.update()
        except BaseException:
            pool.shutdown(cancel_futures=True)
            raise

    results = {}
    for name, design, depth in variants:
        expected = dict(RIGHT[design])
        if name != design:
            expected |= {f"depth_{k}": k >= depth for k in KNOWN_DEPTHS}
        results[name] = {
            "draws": len(right[name]["full"]),
            "right": {condition: float(np.mean(x)) for condition, x in right[name].items()},
            "expected": expected,
        }
    return results


def _submits(action, code: str) -> bool:
    """Check whether an action submits a code, and does nothing else.

    Args:
        action: The action.
        code: The right code.

    Returns:
        Whether the only call of the action is `submit` with this code.
    """
    if action.kind != "call" or len(action.content) != 1 or action.content[0][0] != "submit":
        return False
    return action.content[0][1] == normalize_arguments({"code": code})


def main(arguments: list[str] | None = None) -> None:
    """Run the known tasks in AKV, and write and print the result.

    Args:
        arguments: The options. Those of the process if None.

    Raises:
        ValueError: If the server runs another model.
    """
    parser = argparse.ArgumentParser(
        prog="kv-retention known", description="Run tasks whose answer is known, in AKV."
    )
    parser.add_argument("model", help="a name in configs/models, or a .yaml file")
    parser.add_argument("out", type=Path)
    parser.add_argument("--tasks", type=int, default=25, help="per design")
    parser.add_argument("--draws", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--server", default="http://localhost:30000", help="of AKV")
    parser.add_argument("--workers", type=positive, default=WORKERS, help="tasks at the same time")
    args = parser.parse_args(arguments)
    try:
        model = find_config(args.model)
    except ConfigError as error:
        parser.error(str(error))
    settings, tokenizer = model.settings(), load_tokenizer(model.name)
    server = Akv(args.server)
    if server.model() != model.name:
        raise ValueError(f"the server runs {server.model()}")

    def sample(call, conditions, label):
        """Draw the actions of a step from the server.

        Args:
            call: The step.
            conditions: The conditions to measure.
            label: The name of the step, which is not used here.

        Returns:
            The actions of every condition, by its name.
        """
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

    # Builds the compiler once, before the threads need it.
    compile_program(np.array([0]), np.array([NEVER]))
    answers = check_known_answers(sample, tokenizer, settings, args.tasks, args.seed, args.workers)
    result = {"model": model.name, "seed": args.seed, "answers": answers}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps(result, indent=2))
