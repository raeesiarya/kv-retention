"""What the recorder must know about each model: how its chat format marks the start
of a message, and the sampling settings the server applies when a request sets none.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ChatFormat:
    """Token ids that open a message. Every message is `start`, then its role.

    A role that is none of `user`, `assistant` and `instructions` is a tool (gpt-oss
    names the tool in the role, `functions.search to=assistant`).
    """

    start: int
    user: int
    assistant: int
    instructions: tuple[int, ...]
    # What follows the role `user` if the message holds tool responses. Empty if tool
    # responses never have this role.
    tool_response: tuple[int, ...] = ()


# <|im_start|>, then "user", "assistant", "system"; "\n<tool_response" without its ">",
# which is one token with the line breaks after it
QWEN = ChatFormat(
    start=151644,
    user=872,
    assistant=77091,
    instructions=(8948,),
    tool_response=(198, 27, 14172, 9655),
)
# <|start|>, then "user", "assistant", "system", "developer"
HARMONY = ChatFormat(start=200006, user=1428, assistant=173781, instructions=(17360, 77944))

# vLLM's values for settings that neither the request nor generation_config.json sets.
NEUTRAL_SAMPLING = {
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "min_p": 0.0,
    "repetition_penalty": 1.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
}


@dataclass(frozen=True)
class Model:
    chat_format: ChatFormat
    # The tokens that end an output, `eos_token_id` in generation_config.json.
    stop_ids: tuple[int, ...]
    # The sampling part of generation_config.json on Hugging Face.
    generation_config: dict = field(default_factory=dict)

    @property
    def default_sampling(self) -> dict:
        return NEUTRAL_SAMPLING | self.generation_config


MODELS = {
    "Qwen/Qwen2.5-7B-Instruct-1M": Model(
        QWEN,
        (151645, 151643),
        {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.05},
    ),
    "openai/gpt-oss-20b": Model(HARMONY, (200002, 199999, 200012)),
    "openai/gpt-oss-120b": Model(HARMONY, (200002, 199999, 200012)),
}
