"""The action A(y) of an output y."""

import json
import re
import string
import unicodedata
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


def parse_action(text: str, finished: bool, answers: bool, thinks: bool = False) -> Action:
    """The action of a decoded output, with its special tokens.

    `finished` is false if the output was cut off at the token limit. `answers` tells
    whether the agent may end with an answer in plain text. mini-swe-agent requires a tool
    call in every output. `thinks` tells that the output begins inside of the reasoning. The
    action follows after </think>, and a call that the reasoning only mentions is none.
    """
    if thinks:
        _, closed, text = text.partition("</think>")
        if not closed:
            return MALFORMED
    harmony = "<|channel|>" in text or "<|message|>" in text
    calls, answer = _parse_harmony(text) if harmony else _parse_hermes(text)
    if calls is None:
        return MALFORMED
    if calls:
        return Action("call", tuple(calls))
    if answers and finished and answer.strip():
        return Action("answer", (normalize_answer(answer),))
    return MALFORMED


def _parse_hermes(text: str) -> tuple[list | None, str]:
    """Qwen2.5: <tool_call>{"name": ..., "arguments": {...}}</tool_call>"""
    calls = []
    for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        try:
            call = json.loads(re.sub(r"<\|\w+\|>", "", body))
            calls.append((str(call["name"]), normalize_arguments(call["arguments"])))
        except (ValueError, KeyError, TypeError):
            return None, ""
    return calls, re.sub(r"<\|(im_end|endoftext)\|>", "", text)


def _parse_harmony(text: str) -> tuple[list | None, str]:
    """gpt-oss: messages of the form header<|message|>body<|end|>, where the header names
    the recipient of a tool call or the channel. The first header has no <|start|>."""
    calls, answer = [], ""
    for message in text.split("<|start|>"):
        header, separator, rest = message.partition("<|message|>")
        body, end = re.match(r"(.*?)(<\|(?:end|call|return)\|>|$)", rest, re.DOTALL).groups()
        recipient = re.search(r"to=(?:functions\.)?([\w.-]+)", header)
        if recipient:
            if not separator or end != "<|call|>":
                return None, ""
            calls.append((recipient.group(1), normalize_arguments(body)))
        elif "<|channel|>final" in header:
            answer += body
    return calls, answer


def normalize_arguments(arguments) -> str:
    """Arguments as JSON with sorted keys. White space around strings is removed, white
    space inside is kept, since it has a meaning in shell commands and code."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return arguments.strip()
    return json.dumps(_strip(arguments), sort_keys=True, ensure_ascii=False)


def _strip(value):
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        return [_strip(item) for item in value]
    if isinstance(value, dict):
        return {key: _strip(item) for key, item in value.items()}
    return value


EXACT_ANSWER = re.compile(
    r"Exact Answer\W*?:\**(.*?)(?=\n\W*(?:Confidence|Exact Answer)\W*?:|\Z)", re.DOTALL
)


def normalize_answer(text: str) -> str:
    """The answer in the field "Exact Answer" that the prompt of BrowseComp-Plus asks for,
    or the whole text without this field, normalized as in the evaluation of SQuAD: lower
    case, without punctuation, articles and extra white space."""
    fields = EXACT_ANSWER.findall(text)
    if fields and fields[-1].strip():
        text = fields[-1]
    text = unicodedata.normalize("NFKC", text).lower()
    bare = "".join(c for c in text if c not in string.punctuation)
    bare = " ".join(re.sub(r"\b(a|an|the)\b", " ", bare).split())
    return bare or " ".join(text.split())  # answers such as "?" or "A" keep their text
