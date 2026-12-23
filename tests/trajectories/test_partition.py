import numpy as np
import pytest

from kv_retention.trajectories.partition import (
    PartitionError,
    Source,
    count_message_turns,
    count_turns,
    harness_messages,
    partition,
)
from tests.formats import HARMONY_FORMAT as HARMONY
from tests.formats import QWEN3, TONGYI, settings_of
from tests.formats import QWEN_FORMAT as QWEN

START, USER, OWN, SYSTEM = QWEN.start, QWEN.user, QWEN.assistant, QWEN.instructions[0]
P, S, O, N = Source  # noqa: E741


def message(role, length):
    """Write a message with made up tokens.

    Args:
        role: The token of the role.
        length: The number of tokens after the role.

    Returns:
        The token ids.
    """
    return [START, role, *[7] * (length - 2)]


def test_sources_and_turns():
    """Find the source and turn of every message of a short context."""
    parts = [
        (message(SYSTEM, 5), P, -1),
        (message(USER, 6), P, -1),
        (message(OWN, 4), S, 0),
        (message(USER, 9), O, 0),
        (message(OWN, 3), S, 1),
        (message(USER, 8), N, 1),
        ([START, OWN, 198], N, 1),
    ]
    source, turn = partition(np.concatenate([p[0] for p in parts]), QWEN)
    assert source.tolist() == [s for ids, s, _ in parts for _ in ids]
    assert turn.tolist() == [t for ids, _, t in parts for _ in ids]
    assert count_turns(turn) == 2


def test_first_step_has_only_the_prefix_as_newest():
    """Give the first step no newest tool response but the generation prefix."""
    source, turn = partition(message(SYSTEM, 4) + message(USER, 4) + [START, OWN, 198], QWEN)
    assert source.tolist() == [P] * 8 + [N] * 3
    assert count_turns(turn) == 0


def test_consecutive_own_messages_are_one_turn():
    """Count messages of the agent that follow each other as one turn."""
    # gpt-oss writes its reasoning and its tool call as two messages.
    start, user, own = HARMONY.start, HARMONY.user, HARMONY.assistant
    tool = 44580
    ids = [start, user, 7, start, own, 7, start, own, 8, start, tool, 7, start, tool, 7, start, own]
    source, turn = partition(ids, HARMONY)
    assert source.tolist() == [P] * 3 + [S] * 6 + [N] * 8
    assert turn.tolist() == [-1] * 3 + [0] * 14


@pytest.mark.parametrize(
    "ids",
    [
        [],
        [7, *message(USER, 3), START, OWN, 198],
        message(USER, 4),
        [*message(USER, 4), START],
        [*message(SYSTEM, 4), START, OWN, 198],
        [*message(OWN, 4), *message(USER, 4), START, OWN, 198],
        [*message(USER, 4), *message(OWN, 9)],
    ],
)
def test_malformed_prompts_are_rejected(ids):
    """Refuse prompts without the structure of an agent context.

    Args:
        ids: The token ids.
    """
    with pytest.raises(PartitionError):
        partition(np.array(ids, dtype=np.int32), QWEN)


def test_harness_messages_are_marked():
    """Tell error messages of the harness from tool responses."""
    response = [START, USER, *QWEN.tool_response, 7]
    parts = [
        (message(USER, 6), False),
        (message(OWN, 4), False),
        (response, False),
        (message(USER, 9), True),
        (message(OWN, 4), False),
        (response, False),
        (message(USER, 3), True),
        ([START, OWN, 198], False),
    ]
    ids = np.concatenate([p[0] for p in parts])
    marked = harness_messages(ids, partition(ids, QWEN)[0], QWEN)
    assert marked.tolist() == [m for part, m in parts for _ in part]


def test_count_message_turns():
    """Count the same turns in the messages of a request."""
    messages = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "a"},
        {"role": "assistant", "content": None, "tool_calls": [{}]},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "e"},
        {"role": "assistant", "content": "b"},
    ]
    assert count_message_turns(messages) == 2


def test_empty_messages_are_turns_where_the_template_renders_them():
    """Count a message without content only if the template renders it."""
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}]
    messages += [{"role": "user", "content": "e"}, {"role": "assistant", "content": "b"}]
    assert (count_message_turns(messages), count_message_turns(messages, True)) == (1, 2)


@pytest.mark.parametrize(("name", "opening"), [(QWEN3, "<think>\n"), (TONGYI, "")])
def test_context_with_reasoning(tokenizers, name, opening):
    """An answer that is cut off in its reasoning is an empty message in the next prompt.

    Args:
        tokenizers: The tokenizers by the name of the model.
        name: The name of the model.
        opening: What the template opens an output with, after the role.
    """
    tokenizer, model = tokenizers[name], settings_of(name)
    function = {"name": "bash", "arguments": {"command": "ls"}}
    call = {"role": "assistant", "content": "", "reasoning_content": "thought"}
    messages = [
        {"role": "user", "content": "q"},
        call | {"tool_calls": [{"type": "function", "function": function}]},
        {"role": "tool", "content": "observed"},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "format error"},
    ]
    for count in (3, 5):
        text = tokenizer.apply_chat_template(
            messages[:count], add_generation_prompt=True, tokenize=False
        )
        assert text.endswith("<|im_start|>assistant\n" + opening)
        ids = np.array(tokenizer.encode(text, add_special_tokens=False))
        source, turn = partition(ids, model.chat_format)
        assert count_turns(turn) == count_message_turns(messages[:count], True) == count // 2
        assert "observed" in tokenizer.decode(ids[source == (N if count == 3 else O)])
        marked = tokenizer.decode(ids[harness_messages(ids, source, model.chat_format)])
        assert ("format error" in marked) == (count == 5) and "observed" not in marked
        assert ("thought" in tokenizer.decode(ids[source == S])) == (count == 3)
