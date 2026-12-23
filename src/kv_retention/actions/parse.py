"""The action A(y) of an output y."""

import json
import re
import string
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Action:
    """Two outputs have the same action if these are equal.

    `kind` is "call", "answer" or "malformed". Harnesses answer an output without a valid
    action with an error message that does not depend on what the model wrote, so all
    malformed outputs are the same action.
    """

    kind: str
    content: tuple = ()


MALFORMED = Action("malformed")


def parse_action(
    text: str, finished: bool, chat_format, answers: Callable[[str], str] | None
) -> Action:
    """Read the action of a decoded output.

    If the output begins inside of the reasoning, the action follows after </think>, and a call
    that the reasoning only mentions is none.

    Args:
        text: The output with its special tokens.
        finished: False if the output was cut off at the token limit.
        chat_format: The chat format of the model.
        answers: Normalizes an answer in plain text. None if the agent has to call a tool in
            every output.

    Returns:
        The action, which is `MALFORMED` if the output has no valid one.
    """
    if chat_format.thinks:
        _, closed, text = text.partition("</think>")
        if not closed:
            return MALFORMED
    calls, answer = chat_format.parse(text)
    if calls is None:
        return MALFORMED
    if calls:
        return Action("call", tuple(calls))
    if answers and finished and answer.strip():
        return Action("answer", (answers(answer),))
    return MALFORMED


def normalize_arguments(arguments) -> str:
    """Write arguments as JSON with sorted keys.

    White space around strings is removed. White space inside is kept, since it has a meaning in
    shell commands and code.

    Args:
        arguments: The arguments, or a string that holds them as JSON.

    Returns:
        The JSON text, or the stripped string if it is not valid JSON.
    """
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments.strip()
    return json.dumps(_strip(arguments), sort_keys=True, ensure_ascii=False)


def _strip(value):
    """Remove the white space around all strings in a JSON value.

    Args:
        value: A string, list, dictionary or other value.

    Returns:
        The same value with stripped strings. Keys are not changed.
    """
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return [_strip(item) for item in value]
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items()}
    return value


def normalize_answer(text: str) -> str:
    """Normalize an answer as in the evaluation of SQuAD.

    Args:
        text: The answer.

    Returns:
        The answer in lower case, without punctuation, articles and extra white space. Answers
        that consist of nothing else keep their text.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    bare = "".join(c for c in text if c not in string.punctuation)
    bare = " ".join(re.sub(r"\b(a|an|the)\b", " ", bare).split())
    return bare or " ".join(text.split())  # answers such as "?" or "A" keep their text
