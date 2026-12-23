import json

import pytest

from kv_retention.actions.parse import MALFORMED, parse_action
from kv_retention.benchmarks.browsecomp import exact_answer

from ..trajectories.conftest import HARMONY_FORMAT, QWEN3_FORMAT, QWEN_FORMAT, TONGYI_FORMAT


def hermes(arguments, name="bash", before="Let me look."):
    body = json.dumps({"name": name, "arguments": arguments})
    return f"{before}\n<tool_call>\n{body}\n</tool_call><|im_end|>"


def harmony(arguments, end="<|call|>", thought="hm"):
    return (
        f"<|channel|>analysis<|message|>{thought}<|end|><|start|>assistant<|channel|>commentary "
        f"to=functions.search <|constrain|>json<|message|>{arguments}{end}"
    )


def action(text, finished=True, answers=exact_answer):
    chat_format = HARMONY_FORMAT if "<|message|>" in text else QWEN_FORMAT
    return parse_action(text, finished, chat_format, answers)


def test_tool_calls_are_compared_without_the_reasoning():
    a = action(hermes({"command": "ls", "x": 1}))
    assert a.kind == "call"
    assert a == action(hermes({"x": 1, "command": " ls\n"}, before="Something else."))
    assert a == action(hermes('{"command": "ls", "x": 1}'))
    assert a != action(hermes({"command": "ls -a", "x": 1}))
    assert a != action(hermes({"command": "ls", "x": 1}, name="sh"))
    # White space inside a command has a meaning.
    assert action(hermes({"command": "a  b"})) != action(hermes({"command": "a b"}))


def test_harmony_tool_calls():
    a = action(harmony('{"q": "x", "k": 1}'))
    assert a.kind == "call" and a.content[0][0] == "search"
    assert a == action(harmony('{"k":1,"q":"x"}', thought="other"))
    assert a != action(harmony('{"q": "y", "k": 1}'))
    # The recipient can also precede the channel.
    text = '<|start|>assistant to=functions.search<|channel|>commentary json<|message|>{"q": "x"}'
    assert action("<|channel|>analysis<|message|>t<|end|>" + text + "<|call|>").kind == "call"


@pytest.mark.parametrize(
    "text",
    [
        "<tool_call>\n{not json}\n</tool_call><|im_end|>",
        '<tool_call>\n{"name": "bash"}\n</tool_call><|im_end|>',
        '<tool_call>\n{"name": "bash", "arg',
        harmony('{"q": "x', end=""),
        "<|channel|>analysis<|message|>only thoughts<|end|>",
        "<|im_end|>",
    ],
)
def test_malformed_outputs_are_one_action(text):
    assert action(text) == MALFORMED


@pytest.mark.parametrize(
    ("chat_format", "opening"), [(QWEN3_FORMAT, ""), (TONGYI_FORMAT, "<think>\n")]
)
def test_output_that_begins_with_reasoning(chat_format, opening):
    def thinking(text, finished=True):
        return parse_action(opening + text, finished, chat_format, exact_answer)

    call = hermes({"command": "ls"}, before="")
    mentioned = hermes({"command": "rm"}, before="I could write")
    assert thinking(f"{mentioned}\n</think>\n\n{call}") == action(call)
    assert thinking(mentioned) == MALFORMED  # the reasoning never ended
    assert thinking("Hm.\n</think>\n\nExact Answer: Ida<|im_end|>").content == ("ida",)


def test_text_without_a_call():
    text = "The bug is fixed.<|im_end|>"
    assert action(text).kind == "answer"
    assert action(text, answers=None) == MALFORMED  # mini-swe-agent
    assert action("The bug is", finished=False) == MALFORMED


def test_answers_are_compared_on_the_exact_answer():
    text = "Explanation: {} [20].\nExact Answer: {}\nConfidence: {}%"
    a = action(text.format("Because", "The Tin Harbour.", 90) + "<|im_end|>")
    assert a.content == ("tin harbour",)
    final = "<|channel|>analysis<|message|>t<|end|><|start|>assistant<|channel|>final<|message|>"
    b = action(final + text.format("Since", "tin  harbour", 40) + "<|return|>")
    assert a == b
    assert a != action(text.format("Because", "Iron Harbour", 90))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("**Exact Answer:** Ida Holm\n**Confidence:** 80%", "ida holm"),
        ("**Exact Answer**: Ida Holm", "ida holm"),
        ("Exact Answer: first\nExact Answer: second\nConfidence: 1%", "second"),
        ("Exact Answer:\nConfidence: 0%", "exact answer confidence 0"),
        ("Exact Answer: A", "a"),
        ("Exact Answer: ?", "?"),
        ("Exact Answer: Blåbær", "blåbær"),
        ("no field", "no field"),
    ],
)
def test_exact_answer(text, expected):
    assert exact_answer(text) == expected
