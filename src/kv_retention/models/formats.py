"""Chat formats: how a family of models marks messages and writes tool calls.

A format is described as text. The token ids come from the tokenizer of each model, so they
are never written down here.
"""

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from kv_retention.actions.parse import normalize_arguments

# The tool calls of an output as (name, arguments), or None if one of them is malformed, and
# the text of the answer.
Parser = Callable[[str], tuple[list | None, str]]


class FormatError(ValueError):
    """The tokenizer or the chat template does not have the format that was named."""


@dataclass(frozen=True)
class ChatFormat:
    """A format with the token ids of one tokenizer. Every message is `start`, then its role.

    A role that is none of `user`, `assistant` and `instructions` is a tool (gpt-oss
    names the tool in the role, `functions.search to=assistant`).
    """

    start: int
    user: int
    assistant: int
    instructions: tuple[int, ...]
    parse: Parser
    # What follows the role `user` if the message holds tool responses. Empty if tool
    # responses never have this role.
    tool_response: tuple[int, ...] = ()
    # The length of the generation prefix that opens an output, at most.
    prefix: int = 3
    # Whether a message without text and tool calls is still rendered, as an empty one. It
    # can hold reasoning that the template leaves out.
    empty_messages: bool = False
    # Whether an output begins with reasoning, which ends at </think>.
    thinks: bool = False


@dataclass(frozen=True)
class Format:
    """A format as text, without the token ids of a tokenizer."""

    start: str
    prefix: str  # what the template adds for the output of the model
    parse: Parser
    instructions: tuple[str, ...] = ("system",)
    tool_response: str = ""
    empty_messages: bool = False
    thinks: bool = False

    def read(self, tokenizer) -> ChatFormat:
        """Find the token ids of the format.

        Args:
            tokenizer: The tokenizer of the model, with its chat template.

        Returns:
            The format with the token ids of this tokenizer.

        Raises:
            FormatError: If the tokenizer or its template does not have this format.
        """

        def encode(text: str) -> list[int]:
            """Tokenize a text without adding special tokens.

            Args:
                text: The text.

            Returns:
                The token ids.
            """
            return tokenizer.encode(text, add_special_tokens=False)

        def single(text: str) -> int:
            """Tokenize a text that has to be one token.

            Args:
                text: The text.

            Returns:
                The token id.

            Raises:
                FormatError: If the text is not exactly one token.
            """
            ids = encode(text)
            if len(ids) != 1:
                raise FormatError(f"{text!r} is {len(ids)} tokens in this tokenizer, not one")
            return ids[0]

        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": "x"}], add_generation_prompt=True, tokenize=False
        )
        if not rendered.endswith(self.prefix):
            raise FormatError(
                f"the chat template opens an output with {rendered[-40:]!r}, not {self.prefix!r}"
            )
        opening: tuple[int, ...] = ()
        if self.tool_response:
            # The last token can include the beginning of the response, so only the tokens
            # that are the same before any response belong to the opening.
            variants = [encode(self.tool_response + after) for after in ("x", "\n", "\n\n", "  x")]
            opening = tuple(os.path.commonprefix(variants))  # noqa: RUF071, these are no paths
        return ChatFormat(
            start=single(self.start),
            user=single("user"),
            assistant=single("assistant"),
            instructions=tuple(single(role) for role in self.instructions),
            parse=self.parse,
            tool_response=opening,
            prefix=len(encode(self.prefix)),
            empty_messages=self.empty_messages,
            thinks=self.thinks,
        )


def parse_hermes(text: str) -> tuple[list | None, str]:
    """Read calls of the form <tool_call>{"name": ..., "arguments": {...}}</tool_call>.

    Args:
        text: The output, without its reasoning.

    Returns:
        The calls and the text, see `Parser`.
    """
    calls = []
    for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.DOTALL):
        try:
            call = json.loads(re.sub(r"<\|\w+\|>", "", body))
            calls.append((str(call["name"]), normalize_arguments(call["arguments"])))
        except (ValueError, KeyError, TypeError):
            return None, ""
    return calls, re.sub(r"<\|(im_end|endoftext)\|>", "", text)


def parse_harmony(text: str) -> tuple[list | None, str]:
    """Read messages of the form header<|message|>body<|end|>.

    The header names the recipient of a tool call or the channel. The first header has no
    <|start|>.

    Args:
        text: The output.

    Returns:
        The calls and the text of the final channel, see `Parser`.
    """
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


FORMATS = {
    # Qwen2.5
    "hermes": Format(
        start="<|im_start|>",
        prefix="<|im_start|>assistant\n",
        parse=parse_hermes,
        tool_response="\n<tool_response>\n",
    ),
    # Qwen3 models that always reason
    "hermes-thinking": Format(
        start="<|im_start|>",
        prefix="<|im_start|>assistant\n<think>\n",
        parse=parse_hermes,
        tool_response="\n<tool_response>\n",
        empty_messages=True,
        thinks=True,
    ),
    # Tongyi DeepResearch. As Qwen3, but the model opens the reasoning and not the template.
    "hermes-think-tag": Format(
        start="<|im_start|>",
        prefix="<|im_start|>assistant\n",
        parse=parse_hermes,
        tool_response="\n<tool_response>\n",
        empty_messages=True,
        thinks=True,
    ),
    # gpt-oss
    "harmony": Format(
        start="<|start|>",
        prefix="<|start|>assistant",
        parse=parse_harmony,
        instructions=("system", "developer"),
    ),
}
