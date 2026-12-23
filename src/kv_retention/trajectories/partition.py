"""The partition of a context by source.

The partition is read from the token ids the server returned, at the special tokens that
open a message. The chat template is never rendered again here, so the partition cannot
disagree with what the model saw.
"""

from enum import IntEnum

import numpy as np

from kv_retention.models.formats import ChatFormat


class Source(IntEnum):
    """The part of the context that a token belongs to."""

    INSTRUCTIONS = 0  # P
    OWN = 1  # S_t
    OLD_TOOL = 2  # O_t
    NEW_TOOL = 3  # N_t


class PartitionError(ValueError):
    """The token ids do not have the structure of an agent context."""


def partition(prompt_ids: np.ndarray, chat_format: ChatFormat) -> tuple[np.ndarray, np.ndarray]:
    """Find the source and the turn of every token of a prompt.

    Conventions:
    - The tokens that open and close a message belong to the message.
    - P is everything up to and including the first user message. Tool definitions are
      part of the system or developer message and therefore of P.
    - After that, assistant messages are the agent's own, and every other message is a
      tool response. Harnesses send tool responses and their own error messages under
      the role `user`, so the role alone does not identify the source.
    - N_t is everything after the agent's last message, including the generation prefix
      that opens the output. At the first step it is the generation prefix alone.

    Turns count the agent's model calls from 0. An own message has the turn that wrote
    it, a tool response the turn it answers, and P has turn -1. An error message of the
    harness that precedes the agent's first own message also has turn -1.

    Args:
        prompt_ids: The token ids of the prompt.
        chat_format: The chat format of the model.

    Returns:
        The source and the turn of every token.

    Raises:
        PartitionError: If the prompt does not have the structure of an agent context.
    """
    prompt_ids = np.asarray(prompt_ids)
    starts = np.flatnonzero(prompt_ids == chat_format.start)
    if len(starts) == 0 or starts[0] != 0:
        raise PartitionError("the prompt does not begin with a message")
    if starts[-1] + 1 >= len(prompt_ids):
        raise PartitionError("the prompt ends inside a message header")
    roles = prompt_ids[starts + 1]
    # The prefix is <|im_start|>assistant\n for Qwen2.5, the same and <think>\n for Qwen3, and
    # <|start|>assistant for gpt-oss.
    if roles[-1] != chat_format.assistant or len(prompt_ids) - starts[-1] > chat_format.prefix:
        raise PartitionError("the prompt does not end with a generation prefix")

    users = np.flatnonzero(roles == chat_format.user)
    if len(users) == 0:
        raise PartitionError("the prompt has no user message")
    first_user = users[0]
    if not np.isin(roles[:first_user], chat_format.instructions).all():
        raise PartitionError("a message other than the instructions precedes the user message")

    source = np.empty(len(prompt_ids), dtype=np.uint8)
    turn = np.empty(len(prompt_ids), dtype=np.int32)
    ends = np.append(starts[1:], len(prompt_ids))
    current, previous_own = -1, False
    last = len(starts) - 1
    for i, (start, end) in enumerate(zip(starts, ends, strict=True)):
        own = roles[i] == chat_format.assistant and i != last
        if i <= first_user:
            source[start:end] = Source.INSTRUCTIONS
        elif own:
            current += not previous_own
            source[start:end] = Source.OWN
        else:
            source[start:end] = Source.OLD_TOOL
        turn[start:end] = -1 if i <= first_user else current
        previous_own = own

    own_tokens = np.flatnonzero(source == Source.OWN)
    newest = own_tokens[-1] + 1 if len(own_tokens) else ends[first_user]
    source[newest:] = Source.NEW_TOOL
    return source, turn


def harness_messages(
    prompt_ids: np.ndarray, source: np.ndarray, chat_format: ChatFormat
) -> np.ndarray:
    """Mark the tokens of messages that the harness wrote itself.

    These are its error messages, such as the one after a malformed tool call. They count
    as tool responses in the partition, because the agent has to react to them in the same
    way, and the mark allows results to be reported without them. An error that a tool
    returns is a tool response and is not marked.

    Args:
        prompt_ids: The token ids of the prompt.
        source: The source of every token, from `partition`.
        chat_format: The chat format of the model.

    Returns:
        A mask over the prompt.
    """
    prompt_ids = np.asarray(prompt_ids)
    marked = np.zeros(len(prompt_ids), dtype=bool)
    starts = np.flatnonzero(prompt_ids == chat_format.start)
    opening = chat_format.tool_response
    for start, end in zip(starts, np.append(starts[1:], len(prompt_ids)), strict=True):
        if prompt_ids[start + 1] != chat_format.user or source[start] == Source.INSTRUCTIONS:
            continue
        body = tuple(prompt_ids[start + 2 : start + 2 + len(opening)].tolist())
        marked[start:end] = not opening or body != opening
    return marked


def count_turns(turn: np.ndarray) -> int:
    """Count the agent's turns in a context.

    Args:
        turn: The turn of every token, from `partition`.

    Returns:
        The number of turns.
    """
    return int(turn.max()) + 1 if len(turn) else 0


def count_message_turns(messages: list[dict], empty_messages: bool = False) -> int:
    """Count the agent's turns in the messages of a chat request.

    Args:
        messages: The messages.
        empty_messages: Whether the template renders messages without text and tool calls.

    Returns:
        The number of turns.
    """
    turns, previous_own = 0, False
    for message in messages:
        own = message["role"] == "assistant"
        empty = not (message.get("content") or message.get("tool_calls"))
        if own and empty and not empty_messages:
            continue
        turns += own and not previous_own
        previous_own = own
    return turns
