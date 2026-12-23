import json
from types import SimpleNamespace

import numpy as np
import pytest

from kv_retention.actions.parse import MALFORMED, Action
from kv_retention.calibration.known import as_call, make_task
from kv_retention.measure.steps import chosen_steps, only_in_old, tool_label, tool_labels
from tests.context import N, O, P, S
from tests.formats import GPT_OSS, QWEN3, TONGYI, settings_of


def test_chosen_steps():
    """Choose the same steps every time, where more steps contain fewer."""

    def task(name, length):
        """Create a task whose first two steps have no old tool responses.

        Args:
            name: The id of the task.
            length: The number of steps.

        Returns:
            An object with what `chosen_steps` reads.
        """
        sources = [np.array([P, S, O, N] if i > 1 else [P, N]) for i in range(length)]
        return SimpleNamespace(task_id=name, steps=[SimpleNamespace(source=x) for x in sources])

    long = task("a", 40)
    assert chosen_steps(long, None, 0) == list(range(40))
    ten = chosen_steps(long, 10, 0)
    assert len(set(ten)) == 10 and ten == sorted(ten) and min(ten) > 1
    assert ten == chosen_steps(long, 10, 0)
    assert set(chosen_steps(long, 5, 0)) < set(ten)
    assert ten != chosen_steps(long, 10, 1) and ten != chosen_steps(task("b", 40), 10, 0)
    assert chosen_steps(task("a", 6), 10, 0) == [2, 3, 4, 5]
    assert chosen_steps(task("a", 2), 10, 0) == []


@pytest.mark.parametrize("name", [QWEN3, TONGYI, GPT_OSS])
def test_details_that_only_old_responses_have(tokenizers, name):
    """Find the code in the action if nothing else that the step sees has it.

    Args:
        tokenizers: The tokenizers by the name of the model.
        name: The name of the model.
    """
    tokenizer = tokenizers[name]

    def found(design, code=None, depth=1):
        """Look for details in the action of a known task.

        Args:
            design: The design of the task.
            code: The code that is submitted. The right one if None.
            depth: The place of the table.

        Returns:
            The details, and the right code.
        """
        task = make_task(design, np.random.default_rng(0), depth=depth)
        call = as_call(task, tokenizer, settings_of(name))
        arguments = json.dumps({"code": code or task.code})
        return only_in_old(call, Action("call", (("submit", arguments),)), tokenizer), task.code

    for design in ("raw", "latent"):
        words, code = found(design)
        assert words == [code]
    for design in ("reflex", "written"):
        assert found(design)[0] == []  # the step sees the code
    assert found("raw", "no-such-code")[0] == []
    task = make_task("raw", np.random.default_rng(0))
    call = as_call(task, tokenizer, settings_of(name))
    assert only_in_old(call, MALFORMED, tokenizer) == []


def test_tool_label():
    """Name the program that a shell command runs, and nothing around it."""

    def bash(command):
        """Create the action of a shell command.

        Args:
            command: The command.

        Returns:
            The action.
        """
        return Action("call", (("bash", json.dumps({"command": command})),))

    assert tool_label(bash("grep -rn x .")) == "bash:grep"
    assert tool_label(bash("cd /testbed && /usr/bin/python t.py")) == "bash:python"
    assert tool_label(bash("cd a; A=1 B=2 make")) == "bash:make"
    assert tool_label(bash("")) == "bash"
    assert tool_label(Action("call", (("search", '{"q": "x"}'),))) == "search"
    assert tool_label(MALFORMED) == "malformed"
    two = Action("call", (*bash("ls -l").content, *bash("cat x").content))
    assert tool_label(two) == "bash:ls" and tool_labels(two) == "bash:ls + bash:cat"
